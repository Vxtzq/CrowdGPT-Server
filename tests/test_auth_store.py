"""The account store: users.json on disk, sessions kept as hashes, password hashing."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server.auth.store import (
    LEGACY_PBKDF2_ITERATIONS, PBKDF2_ITERATIONS, UserStore, hash_password, session_key, trust_score)


def _sha(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class StoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "users.json"
        self.store = UserStore(self.path, sessions_per_account=3)

    def test_starts_empty(self):
        self.assertEqual(self.store.db, {"users": {}, "tokens": {}})

    def test_save_then_load_round_trips_without_temp_file(self):
        self.store.db["users"]["u1"] = {"name": "a"}
        self.store.save()
        self.assertFalse(self.path.with_suffix(".json.tmp").exists())
        fresh = UserStore(self.path)
        fresh.load()
        self.assertEqual(fresh.db["users"], {"u1": {"name": "a"}})

    def test_load_without_a_file_keeps_the_empty_db(self):
        self.store.load()
        self.assertEqual(self.store.db, {"users": {}, "tokens": {}})

    def test_unreadable_file_raises_instead_of_starting_empty(self):
        self.path.write_text('{"users": {"u1"', encoding="utf-8")
        self.store.db["users"]["keep"] = {}
        with self.assertRaises(json.JSONDecodeError):
            self.store.load()
        self.assertEqual(self.store.db["users"], {"keep": {}})
        self.assertEqual(self.path.read_text(encoding="utf-8"), '{"users": {"u1"')

    def test_load_stores_clear_text_sessions_as_hashes(self):
        raw = "a" * 43
        self.path.write_text(json.dumps({"users": {"u1": {}}, "tokens": {raw: "u1"}}), encoding="utf-8")
        self.store.load()
        self.assertEqual(self.store.db["tokens"], {_sha(raw): "u1"})
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["tokens"], {_sha(raw): "u1"})

    def test_commit_writes_before_swapping_in(self):
        self.store.commit({"users": {"u2": {}}, "tokens": {}})
        self.assertEqual(self.store.db["users"], {"u2": {}})
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["users"], {"u2": {}})

    def test_failed_commit_keeps_the_old_db(self):
        self.store.path = self.path.parent / "missing" / "users.json"
        before = self.store.db
        with self.assertRaises(OSError):
            self.store.commit({"users": {"u2": {}}, "tokens": {}})
        self.assertIs(self.store.db, before)


    def test_replace_user_swaps_in_one_account_and_optionally_the_sessions(self):
        self.store.db = {"users": {"u1": {"n": 1}, "u2": {"n": 2}}, "tokens": {"k": "u1"}}
        before = self.store.db
        self.store.replace_user("u1", {"n": 10})
        self.assertEqual(self.store.db["users"], {"u1": {"n": 10}, "u2": {"n": 2}})
        self.assertEqual(self.store.db["tokens"], {"k": "u1"})
        self.assertEqual(before["users"]["u1"], {"n": 1})          # the old dict was not mutated
        self.store.replace_user("u2", {"n": 20}, tokens={})
        self.assertEqual(self.store.db["tokens"], {})
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["users"]["u2"], {"n": 20})

    def test_global_rank_orders_by_tokens(self):
        self.store.db["users"] = {u: {"uuid": u, "stats": {"totalTokens": t}} for u, t in (("a", 5), ("b", 50), ("c", 1))}
        self.assertEqual([self.store.global_rank(u) for u in ("b", "a", "c", "nobody")], [1, 2, 3, 0])


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.store = UserStore(Path("unused.json"), sessions_per_account=3)

    def test_sessions_are_kept_as_hashes(self):
        self.store.add_session("tok", "u1")
        self.assertEqual(self.store.db["tokens"], {_sha("tok"): "u1"})
        self.assertEqual(session_key("tok"), _sha("tok"))
        self.assertEqual(self.store.session_owner("tok"), "u1")
        self.assertIsNone(self.store.session_owner(""))
        self.assertIsNone(self.store.session_owner("other"))

    def test_an_account_keeps_only_its_newest_sessions(self):
        self.store.add_session("other", "u2")
        for i in range(5):
            self.store.add_session(f"t{i}", "u1")
        self.assertEqual([o for o in map(self.store.session_owner, ("t0", "t1", "t2", "t3", "t4"))],
                         [None, None, "u1", "u1", "u1"])
        self.assertEqual(self.store.session_owner("other"), "u2")

    def test_zero_means_no_cap(self):
        self.store.sessions_per_account = 0
        for i in range(10):
            self.store.add_session(f"t{i}", "u1")
        self.assertEqual(len(self.store.db["tokens"]), 10)


class TrustScoreTest(unittest.TestCase):
    def test_grows_with_contributions_and_drops_with_flags(self):
        self.assertEqual(trust_score({}), 0.5)
        self.assertEqual(trust_score({"contributions": 100}), 1.0)
        self.assertEqual(trust_score({"contributions": 500}), 1.0)
        self.assertEqual(trust_score({"contributions": 100, "byzantine_flags": 2}), 0.8)
        self.assertEqual(trust_score({"byzantine_flags": 9}), 0.0)


class PasswordTest(unittest.TestCase):
    def test_pbkdf2_sha256(self):
        expected = hashlib.pbkdf2_hmac("sha256", b"pw", b"salt", 1000).hex()
        self.assertEqual(hash_password("pw", "salt", 1000), expected)

    def test_default_count_is_the_legacy_one(self):
        self.assertEqual(LEGACY_PBKDF2_ITERATIONS, 100_000)
        self.assertEqual(PBKDF2_ITERATIONS, 600_000)
        self.assertEqual(hash_password("pw", "salt"), hash_password("pw", "salt", LEGACY_PBKDF2_ITERATIONS))


if __name__ == "__main__":
    unittest.main()
