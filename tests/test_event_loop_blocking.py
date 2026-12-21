"""Slow work and threading locks must stay off the event loop, or one upload stalls every client."""

import ast
import secrets
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from crowdgpt_server.accounts import hash_password

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
THREAD_LOCKS = {"pool_lock", "uploads_lock", "USERS.lock", "shard_lock", "stats_lock"}
# submit_chunk only updates byte counters under uploads_lock, and no holder of that lock does large IO.
# startup runs once before the server accepts requests.
ALLOWED = {"submit_chunk": {"uploads_lock"}, "startup": THREAD_LOCKS}


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in server.py")


def _locks_taken(node):
    return {ast.unparse(item.context_expr) for w in ast.walk(node) if isinstance(w, ast.With)
            for item in w.items} & THREAD_LOCKS


def _calls(node, name):
    return [c for c in ast.walk(node) if isinstance(c, ast.Call)
            and getattr(c.func, "id", getattr(c.func, "attr", None)) == name]


def _load(names, ns):
    funcs = []
    for n in names:
        f = _function(n)
        f.decorator_list = []
        funcs.append(f)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class _HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(status_code, detail)
        self.status_code = status_code


class AsyncHandlerTest(unittest.TestCase):
    def test_no_threading_lock_inside_async_handlers(self):
        for node in TREE.body:
            if isinstance(node, ast.AsyncFunctionDef):
                self.assertEqual(_locks_taken(node) - ALLOWED.get(node.name, set()), set(), node.name)

    def test_heavy_handlers_hand_off_to_a_worker_thread(self):
        for name in ("submit_init", "submit_finalize"):
            self.assertTrue(_calls(_function(name), "_run_upload"), name)
        for name in ("object_put", "register", "auth_login"):
            self.assertTrue(_calls(_function(name), "run_in_threadpool"), name)

    def test_delta_uploads_never_use_the_request_pool(self):
        """A 1.3 GB decode on the shared pool starves every heartbeat queued behind it.

        `_run_upload` dispatches to a dedicated ThreadPoolExecutor sized to the disk
        concurrency the coordinator allows, so waiting for an upload slot costs a queue entry
        instead of a held request-pool thread.
        """
        for name in ("submit_delta", "submit_init"):
            self.assertFalse(_calls(_function(name), "run_in_threadpool"), name)
        # submit_finalize's async branch may use the request pool ONLY to dispatch
        # _start_async_finalize (register + spawn a thread; the delta work runs on
        # that spawned thread, never on the pool thread, and the 202 must not queue
        # behind whole-delta processing on the upload executor). The sync branch —
        # which does the assembling/processing itself — stays on _run_upload.
        _fin = _function("submit_finalize")
        for _call in _calls(_fin, "run_in_threadpool"):
            self.assertEqual(getattr(_call.args[0], "id", None), "_start_async_finalize")
        self.assertTrue(_calls(_fin, "_run_upload"))

    def test_weight_streams_do_not_pin_a_request_thread(self):
        """`iterate_in_threadpool` holds one thread for the whole 1.3 GB response.

        The stream is an async generator that yields through the bulk lane, so the thread is
        released between 8 MB chunks and 100 concurrent downloads cannot exhaust the pool.
        """
        self.assertTrue(_calls(_function("_stream_task_weights"), "_run_bulk"))
        gen = [n for n in ast.walk(_function("_stream_task_weights"))
               if isinstance(n, ast.AsyncFunctionDef)]
        self.assertTrue(gen, "the stream generator must be async")
        self.assertTrue(_calls(gen[0], "_run_bulk"))

    def test_client_key_lookup_takes_no_lock(self):
        # get_client_key runs in the country middleware on the event loop for every request.
        self.assertEqual(_locks_taken(_function("get_client_key")), set())


class PoolMergeTest(unittest.TestCase):
    def test_merge_runs_outside_pool_lock(self):
        sync = _function("_complete_pool_sync")
        self.assertTrue(_calls(sync, "_merge_pool_deltas"))
        for w in ast.walk(sync):
            if isinstance(w, ast.With) and any(getattr(i.context_expr, "id", None) == "pool_lock" for i in w.items):
                self.assertFalse(_calls(w, "_merge_pool_deltas"))


class LoginTest(unittest.TestCase):
    def setUp(self):
        salt = "ab" * 8
        self.saves = []
        self.users = SimpleNamespace(lock=threading.Lock(), save=lambda: self.saves.append(1), db={
            "tokens": {}, "users": {"u1": {
                "uuid": "u1", "username": "Ann", "username_lower": "ann", "salt": salt,
                "password_hash": hash_password("pw123456", salt)}}})
        self.users.add_session = lambda token, uid: self.users.db["tokens"].__setitem__(token, uid)
        self.ns = _load(("_login_user",), {
            "secrets": secrets, "HTTPException": _HTTPException, "hash_password": hash_password,
            "LEGACY_PBKDF2_ITERATIONS": 100000, "PBKDF2_ITERATIONS": 600000, "_UNKNOWN_USER_SALT": "cd" * 8,
            "USERS": self.users, "_is_user_banned": lambda uid: False, "generate_token": lambda: "tok",
            "log": type("L", (), {"info": staticmethod(lambda *a: None)})})

    def test_good_password_issues_token(self):
        out = self.ns["_login_user"]({"username": "ann", "password": "pw123456"})
        self.assertEqual(out["token"], "tok")
        self.assertEqual(self.users.db["tokens"], {"tok": "u1"})
        self.assertEqual(self.saves, [1])

    def test_bad_password_rejected_without_save(self):
        with self.assertRaises(_HTTPException) as cm:
            self.ns["_login_user"]({"username": "ann", "password": "wrong"})
        self.assertEqual(cm.exception.status_code, 401)
        self.assertEqual(self.saves, [])


class RoundStatusTest(unittest.TestCase):
    def test_known_client_does_not_wait_for_shard_lock(self):
        node = _function("get_round_status")
        guarded = [w for w in ast.walk(node) if isinstance(w, ast.If)
                   and any(getattr(i.context_expr, "id", None) == "shard_lock"
                           for b in w.body if isinstance(b, ast.With) for i in b.items)]
        self.assertTrue(guarded, "shard_lock should only be taken inside a 'client not in round' check")


if __name__ == "__main__":
    unittest.main()
