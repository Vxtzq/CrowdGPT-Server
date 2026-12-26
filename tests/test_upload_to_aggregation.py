"""Integration test: client-written delta -> real upload handler -> aggregation.

This drives `process_decompressed_payload` (the code path a real submission takes) with a
payload built in the *client's* wire format (gzip: json header + bf16 base + engram tail),
then feeds the resulting delta file into `apply_round_aggregation`.  It covers the parts a
unit test of either side alone cannot: that `optimizerSteps`/`accum` survive the upload
handler into the delta metadata, that the server re-frames the engram tail with a count,
and that the applied update is exactly `lr * pool_w * step_scale * delta`.

Run:  python3 -m unittest discover -s tests -v
"""
import gzip
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "CrowdGPT"))
from crowdgpt_server import server  # noqa: E402

MODEL_SIZE = 8
ENG_DIM = 2
ENG_BUCKETS = 4
CLIENT_KEY = "ck-test"


def client_payload(vec, *, tokens=1_000_000, opt_steps=2, accum=250, local_steps=500,
                   eng=None, extra=None):
    """Bytes exactly as client.py's `_write_delta_file` emits them (gzip, no engram count)."""
    base = torch.tensor(vec, dtype=torch.float32).to(torch.bfloat16)
    body = {"taskId": "task-1", "loss": 3.5, "localSteps": local_steps,
            "tokensProcessed": tokens, "loraRank": 0, "isDelta": True,
            "weightFormat": "bf16", "hasEngram": bool(eng),
            "engramSparseCount": 0 if not eng else len(eng[0]),
            "deltaCodec": "off", "crossCheckUsed": True, "actualSeed": 1,
            "actualSteps": local_steps, "actualBatchSize": 2,
            "optimizerSteps": opt_steps, "accum": accum,
            "innerOptimizer": "sgd_nesterov", "innerLr": 8e-4,
            "lastLoss": 3.4, "lossStd": 0.1, "lossSamples": 500,
            "deltaSchema": "embproj1"}  # 4.13+ clients; the server refuses others past the projection anchor
    if extra:
        body.update(extra)
    hdr = json.dumps(body).encode()
    out = bytearray(struct.pack("<I", len(hdr)) + hdr)
    out += base.view(torch.int16).numpy().tobytes()
    if eng:
        idx = np.asarray(eng[0], dtype=np.uint32)
        vals = torch.tensor(eng[1], dtype=torch.float32).to(torch.bfloat16)
        out += idx.tobytes()
        out += vals.view(torch.int16).numpy().tobytes()
    return gzip.compress(bytes(out))


class _Req:
    """Enough of a Starlette Request for the upload handler."""
    class _C:
        host = "127.0.0.1"
    client = _C()
    headers = {"X-Client-Id": CLIENT_KEY}
    url = type("U", (), {"path": "/fl/submit"})()


class _ReqSparse(_Req):
    """A client that advertises the sparse codec, so the task-time gate lets it through."""
    headers = {**_Req.headers, "X-Client-Delta-Codec": "sparse"}


class UploadToAggregationTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="upagg_")
        self.addCleanup(scratch.cleanup)
        self.tmp = scratch.name
        deltas = Path(self.tmp) / "deltas"
        deltas.mkdir()
        self._saved = {k: getattr(server, k) for k in (
            "MODEL_SIZE", "ENG_DIM", "ENG_NUM_BUCKETS", "global_weights", "global_engram_weights",
            "global_step", "get_current_user", "handle_checkpoints", "load_model_weights",
            "load_engram_weights", "round_state", "db", "pools", "task_tickets",
            "client_hardware", "ready_pools", "ORCH", "CLIENT_CODEC", "CLIENT_SPARSE_FRAC",
            "DENSE_DELTA_POLICY", "CROWDGPT_AGG_MODE", "CROWDGPT_OUTER_MOMENTUM",
            "_ROUND_TOKENS", "_ROUND_WEIGHT", "ROUND_WEIGHT_BUDGET", "ONLINE_STEP_TOKENS",
            "DELTA_TEMP_DIR", "save_global_state", "active_clients")}
        self._cfg = dict(server.MODEL_CONFIG)
        self._cc = dict(server.CROSS_CHECK)
        self._fl = dict(server.FL_CONFIG)
        self._hard = dict(server.HARDEN)

        server.MODEL_SIZE = MODEL_SIZE
        # These cases exercise the *dense* path, so the deployment accepts dense here. The
        # refusal itself is covered by the two tests below.
        server.CLIENT_CODEC = "off"
        server.DENSE_DELTA_POLICY = "deprecated"
        server.CROWDGPT_AGG_MODE = "online"
        server.CROWDGPT_OUTER_MOMENTUM = 0.0
        # The adaptive round-EMA denominator below; the fixed 50M-token step unit is covered by
        # test_online_diloco_momentum.
        server.ONLINE_STEP_TOKENS = 0
        server._ROUND_TOKENS = {"est": 4_000_000.0, "seen": 0}
        server._ROUND_WEIGHT = {"applied": 0.0}
        server.ROUND_WEIGHT_BUDGET = 1.0
        server.save_global_state = lambda: None
        server.DELTA_TEMP_DIR = deltas
        server.MODEL_CONFIG["dim"] = ENG_DIM
        server.MODEL_CONFIG["engramDim"] = ENG_DIM
        server.ENG_DIM = ENG_DIM
        server.ENG_NUM_BUCKETS = ENG_BUCKETS
        server.global_weights = torch.zeros(MODEL_SIZE, dtype=torch.float32)
        server.global_engram_weights = torch.zeros(ENG_BUCKETS * ENG_DIM, dtype=torch.float32)
        server.global_step = 0
        server.get_current_user = lambda req: None
        server.handle_checkpoints = lambda: None
        server.load_model_weights = lambda: None
        server.load_engram_weights = lambda: None
        server.ORCH = None
        server.FL_CONFIG["WEIGHT_DECAY"] = 0.0
        server.FL_CONFIG["SERVER_LR"] = 1.0
        server.FL_CONFIG["MIN_LR_MULT"] = 1.0
        server.FL_CONFIG["MAX_DELTA_APPLY_NORM"] = 12000.0
        server.HARDEN["LOSS_CHECK_MODE"] = "on"
        server.HARDEN["REQUIRE_TASK_TICKET"] = False
        server.HARDEN["MIN_TRAIN_TIME_S"] = 0
        server.HARDEN["MIN_SUBMIT_INTERVAL_S"] = 0
        server.CROSS_CHECK["TARGET_ACCUM_STEPS"] = 32
        server.round_state = {**server.round_state, "current_round": 3,
                              "is_aggregating": False}
        server.db = {"tasks": {}, "pendingSubmissions": {}, "shardMeta": {}}
        server.db["tasks"]["task-1"] = {
            "poolId": "p1", "shardId": "p1", "chunkIdx": 0, "round": 3,
            "targetLocalSteps": 500, "targetBatchSize": 2, "targetSeed": 1,
            "targetAutocast": "bf16", "targetOptimizer": "any",
            "targetOptimizerSteps": 2,
        }
        server.pools = {}
        server.ready_pools = []
        # two members so a single submission does not complete the pool (which would pop it and
        # start the cross-check thread); we want to inspect the stored delta here.
        server.pools["p1"] = {"pool_id": "p1", "clients": [CLIENT_KEY, "ck-other"],
                              "status": "training", "deltas": {}, "chunk_idx": 0, "round": 3}
        # Both members polled just now, as real ones do. Otherwise the module's cleanup thread
        # (every 60s) evicts them as silent when it fires mid-test, and the submission is then
        # refused as not_pool_member behind a 200 "success".
        server.active_clients = {CLIENT_KEY: time.time(), "ck-other": time.time()}
        server.task_tickets = {}
        server.client_hardware = {CLIENT_KEY: {"autocast": "bf16", "optim": "adamw32"}}

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(server, k, v)
        server.MODEL_CONFIG = self._cfg
        server.CROSS_CHECK = self._cc
        server.FL_CONFIG = self._fl
        server.HARDEN = self._hard

    def _submit(self, vec, eng=None, **kw):
        path = os.path.join(self.tmp, "payload.bin")
        with open(path, "wb") as f:
            f.write(client_payload(vec, eng=eng, **kw))
        resp = server.process_compressed_payload(path, "127.0.0.1", CLIENT_KEY, _Req(), None)
        return resp

    def test_submission_records_optimizer_steps(self):
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        resp = self._submit(vec, eng=([1], [[3.0, 4.0]]))
        self.assertNotIn("error", str(resp).lower(), resp)
        deltas = server.pools["p1"]["deltas"]
        self.assertIn(CLIENT_KEY, deltas)
        path = deltas[CLIENT_KEY]
        md = server._delta_metadata(path)
        self.assertEqual(md["optimizerSteps"], 2)
        self.assertEqual(md["accum"], 250)
        self.assertEqual(md["localSteps"], 500)
        self.assertEqual(md["tokensProcessed"], 1_000_000)
        # the server re-frames the engram tail with a count, so the reader can find it again
        df = server.open_delta(path, MODEL_SIZE)
        idx, vals = server.read_engram_tail(df, ENG_DIM)
        self.assertEqual(idx.tolist(), [1])
        self.assertTrue(torch.allclose(vals.float(), torch.tensor([[3.0, 4.0]]), atol=1e-2))
        os.remove(path)

    def test_consumed_ticket_retry_replays_already_submitted(self):
        """A retry whose first response was lost (proxy 524) must not 403 ticket_consumed."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        saved_anchor = server._EMB_SHARED_AT
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"  # dense test payloads predate the projection gate
        saved = server._ticket_rejection
        try:
            self._submit(vec)
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
            server._ticket_rejection = lambda *a, **k: "ticket_consumed"
            resp = self._submit(vec)
        finally:
            server._ticket_rejection = saved
            server._EMB_SHARED_AT = saved_anchor
        self.assertTrue(resp.get("duplicate"), resp)
        self.assertEqual(resp.get("reason"), "already_submitted")
        os.remove(dpath)

    def test_finalize_retry_for_completed_upload_replays(self):
        """Finalize retried after the upload row is gone replays from the pool by taskId."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        saved_anchor = server._EMB_SHARED_AT
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"  # dense test payloads predate the projection gate
        saved_key = server.get_client_key
        server.get_client_key = lambda req: CLIENT_KEY  # _Req carries no auth/IP key material
        try:
            self._submit(vec)
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
            resp = server._finalize_upload(_Req(), {"uploadId": "0" * 32, "taskId": "task-1"}, "0" * 32)
        finally:
            server._EMB_SHARED_AT = saved_anchor
            server.get_client_key = saved_key
        self.assertTrue(resp.get("duplicate"), resp)
        self.assertEqual(resp.get("reason"), "already_submitted")
        os.remove(dpath)

    def test_async_finalize_completes_and_polls_result(self):
        """async finalize answers 202, finishes in the background, and the poll replays its result."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        payload_gz = client_payload(vec)
        upload_id = "a" * 32
        up_dir = Path(self.tmp) / upload_id
        up_dir.mkdir()
        (up_dir / "part_000000.bin").write_bytes(payload_gz)
        server._active_uploads[upload_id] = {
            "dir": up_dir, "created": time.time(), "last_activity": time.time(),
            "status": "open", "client_key": CLIENT_KEY, "client_ip": "127.0.0.1",
            "user_uuid": None, "chunks": 1, "chunk_size": len(payload_gz),
            "total_bytes": len(payload_gz),
            "checksum": hashlib.sha256(payload_gz).hexdigest(),
            "meta": {"taskId": "task-1", "weightFormat": "bf16", "hasEngram": False,
                     "engramSparseCount": 0},
            "received": {0}, "chunk_sizes": {0: len(payload_gz)},
            "bytes_received": len(payload_gz)}
        server._FINALIZE_RESULTS.pop(upload_id, None)
        saved = (server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR)
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"  # dense test payloads predate the projection gate
        server.get_client_key = lambda req: CLIENT_KEY  # _Req carries no auth/IP key material
        server.UPLOAD_DIR = Path(self.tmp)
        try:
            resp = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(resp.status_code, 202)
            deadline = time.time() + 15
            while True:
                polled = server._finalize_status(upload_id, _Req(), "task-1")
                if polled.status_code != 202 or time.time() > deadline: break
                time.sleep(0.05)
            self.assertEqual(polled.status_code, 200)
            self.assertEqual(json.loads(bytes(polled.body))["status"], "success")
            self.assertIn(CLIENT_KEY, server.pools["p1"]["deltas"])
            again = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(again.status_code, 200)  # replayed, not respawned
            os.remove(server.pools["p1"]["deltas"][CLIENT_KEY])
        finally:
            server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR = saved
            server._active_uploads.pop(upload_id, None)
            server._FINALIZE_RESULTS.pop(upload_id, None)

    def _seed_upload(self, upload_id, payload_gz):
        """An open chunked upload whose single chunk is already on disk."""
        up_dir = Path(self.tmp) / upload_id
        up_dir.mkdir()
        (up_dir / "part_000000.bin").write_bytes(payload_gz)
        server._active_uploads[upload_id] = {
            "dir": up_dir, "created": time.time(), "last_activity": time.time(),
            "status": "open", "client_key": CLIENT_KEY, "client_ip": "127.0.0.1",
            "user_uuid": None, "chunks": 1, "chunk_size": len(payload_gz),
            "total_bytes": len(payload_gz),
            "checksum": hashlib.sha256(payload_gz).hexdigest(),
            "meta": {"taskId": "task-1", "weightFormat": "bf16", "hasEngram": False,
                     "engramSparseCount": 0},
            "received": {0}, "chunk_sizes": {0: len(payload_gz)},
            "bytes_received": len(payload_gz)}

    def _raw_dec_path(self, header, *, declared=None):
        """A decompressed payload file; `declared` forges the 4-byte header length."""
        hdr = json.dumps(header).encode()
        path = os.path.join(self.tmp, "dec.bin")
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(hdr) if declared is None else declared) + hdr)
        return path

    def test_async_finalize_waits_for_a_busy_slot_instead_of_storing_503(self):
        """Async finalize must wait out busy slots: a stored 503 reads as a lost round to the client."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        upload_id = "b" * 32
        self._seed_upload(upload_id, client_payload(vec))
        server._FINALIZE_RESULTS.pop(upload_id, None)
        saved = (server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR,
                 server.upload_slots, server.HARDEN["UPLOAD_SLOT_WAIT_S"],
                 server.HARDEN["UPLOAD_SLOT_WAIT_ASYNC_S"])
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"  # dense test payloads predate the projection gate
        server.get_client_key = lambda req: CLIENT_KEY
        server.UPLOAD_DIR = Path(self.tmp)
        server.HARDEN["UPLOAD_SLOT_WAIT_S"] = 1  # a wrongly-used sync budget would 503 within a second
        server.HARDEN["UPLOAD_SLOT_WAIT_ASYNC_S"] = 30
        server.upload_slots = threading.Semaphore(0)  # every slot busy
        dpath = None
        try:
            resp = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(resp.status_code, 202)
            # Stay past the 1.0s sync-wait floor (`max(1.0, float(wait_s))`) to prove the sync budget is not used.
            deadline = time.time() + 1.4
            while time.time() < deadline:
                polled = server._finalize_status(upload_id, _Req(), "task-1")
                self.assertEqual(polled.status_code, 202)
                self.assertFalse(server._FINALIZE_RESULTS[upload_id].get("done"))
                time.sleep(0.05)
            server.upload_slots.release()
            deadline = time.time() + 15
            while True:
                polled = server._finalize_status(upload_id, _Req(), "task-1")
                if polled.status_code != 202 or time.time() > deadline: break
                time.sleep(0.05)
            self.assertEqual(polled.status_code, 200)
            body = json.loads(bytes(polled.body))
            self.assertEqual(body["status"], "success")
            self.assertFalse(body.get("duplicate"), body)   # a silent refusal also says success
            self.assertIn(CLIENT_KEY, server.pools["p1"]["deltas"])
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        finally:
            (server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR,
             server.upload_slots, server.HARDEN["UPLOAD_SLOT_WAIT_S"],
             server.HARDEN["UPLOAD_SLOT_WAIT_ASYNC_S"]) = saved
            server._active_uploads.pop(upload_id, None)
            server._FINALIZE_RESULTS.pop(upload_id, None)
            if dpath is not None and os.path.exists(dpath): os.remove(dpath)

    def _poll_async_done(self, upload_id, timeout=15):
        deadline = time.time() + timeout
        while True:
            polled = server._finalize_status(upload_id, _Req(), "task-1")
            if polled.status_code != 202 or time.time() > deadline: return polled
            time.sleep(0.05)

    def test_finalize_status_and_start_hide_other_clients_entry(self):
        """The registry is not a capability: a non-owner naming the uploadId gets 404,
        not the stored result (which carries savedPath/loss) or an existence oracle."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        upload_id = "c" * 32
        self._seed_upload(upload_id, client_payload(vec))
        server._FINALIZE_RESULTS.pop(upload_id, None)
        saved = (server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR)
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"
        server.get_client_key = lambda req: CLIENT_KEY
        server.UPLOAD_DIR = Path(self.tmp)
        dpath = None
        try:
            resp = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(self._poll_async_done(upload_id).status_code, 200)
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
            server.get_client_key = lambda req: "ck-other"
            self.assertEqual(server._finalize_status(upload_id, _Req(), "task-1").status_code, 404)
            again = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(again.status_code, 404)
        finally:
            server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR = saved
            server._active_uploads.pop(upload_id, None)
            server._FINALIZE_RESULTS.pop(upload_id, None)
            if dpath is not None and os.path.exists(dpath): os.remove(dpath)

    def test_async_finalize_non_owner_cannot_poison_entry(self):
        """A third party naming the uploadId must not register/spawn: ownership is
        validated first, so no entry is created and the upload stays open."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        upload_id = "d" * 32
        self._seed_upload(upload_id, client_payload(vec))
        server._FINALIZE_RESULTS.pop(upload_id, None)
        saved = (server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR)
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"
        server.UPLOAD_DIR = Path(self.tmp)
        dpath = None
        try:
            server.get_client_key = lambda req: "ck-attacker"
            with self.assertRaises(server.HTTPException) as cm:
                server._start_async_finalize(
                    _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(cm.exception.status_code, 403)
            self.assertNotIn(upload_id, server._FINALIZE_RESULTS)
            self.assertEqual(server._active_uploads[upload_id]["status"], "open")
            server.get_client_key = lambda req: CLIENT_KEY
            resp = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(self._poll_async_done(upload_id).status_code, 200)
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        finally:
            server._EMB_SHARED_AT, server.get_client_key, server.UPLOAD_DIR = saved
            server._active_uploads.pop(upload_id, None)
            server._FINALIZE_RESULTS.pop(upload_id, None)
            if dpath is not None and os.path.exists(dpath): os.remove(dpath)

    def test_async_finalize_error_is_not_terminal_and_respawns(self):
        """A failed async finalize (e.g. 503 slot timeout) surfaces on the poll but
        does not cache terminally: the next async finalize respawns the work."""
        upload_id = "e" * 32
        self._seed_upload(upload_id, client_payload([0.05] * MODEL_SIZE))
        server._FINALIZE_RESULTS.pop(upload_id, None)
        calls = {"n": 0}
        def fake_finalize(request, data, uid, slot_wait_s=None, claimed=False):
            calls["n"] += 1
            if calls["n"] == 1:
                server._active_uploads[uid]["status"] = "open"  # _finalize_upload's finally does this
                raise server.HTTPException(status_code=503, detail="Server busy")
            return {"status": "success", "fake": True}
        saved = (server.get_client_key, server._finalize_upload)
        server.get_client_key = lambda req: CLIENT_KEY
        server._finalize_upload = fake_finalize
        try:
            resp = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(resp.status_code, 202)
            self.assertEqual(self._poll_async_done(upload_id).status_code, 503)  # error surfaced
            self.assertFalse(server._FINALIZE_RESULTS[upload_id].get("done"))
            resp = server._start_async_finalize(
                _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(resp.status_code, 202)  # respawned, not replayed
            polled = self._poll_async_done(upload_id)
            self.assertEqual(polled.status_code, 200)
            self.assertTrue(json.loads(bytes(polled.body)).get("fake"))
            self.assertEqual(calls["n"], 2)
        finally:
            server.get_client_key, server._finalize_upload = saved
            server._active_uploads.pop(upload_id, None)
            server._FINALIZE_RESULTS.pop(upload_id, None)

    def test_async_finalize_slots_exhausted_fails_fast(self):
        """Beyond the bounded background-finalize budget: 503, no entry, upload stays open."""
        upload_id = "f" * 32
        self._seed_upload(upload_id, client_payload([0.05] * MODEL_SIZE))
        server._FINALIZE_RESULTS.pop(upload_id, None)
        saved = server.get_client_key
        server.get_client_key = lambda req: CLIENT_KEY
        acquired = 0
        try:
            while server._ASYNC_FINALIZE_SLOTS.acquire(blocking=False):
                acquired += 1
            self.assertGreater(acquired, 0)
            with self.assertRaises(server.HTTPException) as cm:
                server._start_async_finalize(
                    _Req(), {"uploadId": upload_id, "taskId": "task-1", "async": True}, upload_id)
            self.assertEqual(cm.exception.status_code, 503)
            self.assertNotIn(upload_id, server._FINALIZE_RESULTS)
            self.assertEqual(server._active_uploads[upload_id]["status"], "open")
        finally:
            for _ in range(acquired):
                server._ASYNC_FINALIZE_SLOTS.release()
            server.get_client_key = saved
            server._active_uploads.pop(upload_id, None)
            server._FINALIZE_RESULTS.pop(upload_id, None)

    def test_replay_after_pool_popped_uses_participating_clients(self):
        """Pool popped at completion must not turn a lost-response retry into a 403:
        the durable submitted record replays, for consumed and base_weights_changed."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        saved_anchor = server._EMB_SHARED_AT
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"
        saved = server._ticket_rejection
        try:
            self._submit(vec)
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
            server.pools.pop("p1", None)  # pool completed and was popped before the retry
            for reason in ("ticket_consumed", "base_weights_changed"):
                server._ticket_rejection = lambda *a, _r=reason, **k: _r
                resp = self._submit(vec)
                self.assertTrue(resp.get("duplicate"), resp)
                self.assertEqual(resp.get("reason"), "already_submitted")
            os.remove(dpath)
        finally:
            server._ticket_rejection = saved
            server._EMB_SHARED_AT = saved_anchor

    def test_sync_submit_still_fails_fast_when_no_slot(self):
        """The default (sync) budget is unchanged: no free slot -> 503 after the short wait."""
        path = os.path.join(self.tmp, "payload.bin")
        with open(path, "wb") as f:
            f.write(client_payload([0.05] * MODEL_SIZE))
        saved = (server.upload_slots, server.HARDEN["UPLOAD_SLOT_WAIT_S"])
        server.upload_slots = threading.Semaphore(0)
        server.HARDEN["UPLOAD_SLOT_WAIT_S"] = 1
        try:
            with self.assertRaises(server.HTTPException) as cm:
                server._guarded_process(path, "127.0.0.1", CLIENT_KEY, _Req(), None)
            self.assertEqual(cm.exception.status_code, 503)
        finally:
            server.upload_slots, server.HARDEN["UPLOAD_SLOT_WAIT_S"] = saved

    def test_oversized_header_length_is_refused_before_the_read(self):
        """A forged 4-byte length above the cap is refused, not read into memory."""
        path = self._raw_dec_path({"taskId": "task-1", "weightFormat": "bf16"},
                                   declared=server.MAX_SUBMIT_HEADER_BYTES + 1)
        with self.assertRaises(server.HTTPException) as cm:
            server.process_decompressed_payload(path, "127.0.0.1", CLIENT_KEY, _Req(), None)
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(cm.exception.detail, "Header too large")

    def test_forged_header_length_does_not_replay_a_consumed_ticket(self):
        """Ticket-consumed replay keys on the header taskId; a forged length must not reach it."""
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        saved_anchor = server._EMB_SHARED_AT
        server._EMB_SHARED_AT = "2999-01-01T00:00:00Z"  # dense test payloads predate the projection gate
        saved = server._ticket_rejection
        dpath = None
        try:
            self._submit(vec)
            dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
            server._ticket_rejection = lambda *a, **k: "ticket_consumed"
            honest = self._raw_dec_path({"taskId": "task-1"})
            resp = server.process_decompressed_payload(honest, "127.0.0.1", CLIENT_KEY, _Req(), None)
            self.assertEqual(resp.get("reason"), "already_submitted")
            forged = self._raw_dec_path({"taskId": "task-1"},
                                         declared=server.MAX_SUBMIT_HEADER_BYTES + 1)
            with self.assertRaises(server.HTTPException) as cm:
                server.process_decompressed_payload(forged, "127.0.0.1", CLIENT_KEY, _Req(), None)
            self.assertEqual(cm.exception.status_code, 403)
        finally:
            server._ticket_rejection = saved
            server._EMB_SHARED_AT = saved_anchor
            if dpath is not None and os.path.exists(dpath): os.remove(dpath)

    def test_legacy_client_without_optimizer_steps(self):
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        body_extra = {"optimizerSteps": None}
        path = os.path.join(self.tmp, "payload_legacy.bin")
        payload = client_payload(vec)
        # drop the two new keys entirely: a pre-v2 client never sends them
        hdr_len = struct.unpack("<I", gzip.decompress(payload)[:4])[0]
        raw = gzip.decompress(payload)
        hdr = json.loads(raw[4:4 + hdr_len])
        hdr.pop("optimizerSteps", None)
        hdr.pop("accum", None)
        hdr.pop("innerOptimizer", None)
        hdr.pop("innerLr", None)
        nb = json.dumps(hdr).encode()
        new = struct.pack("<I", len(nb)) + nb + raw[4 + hdr_len:]
        with open(path, "wb") as f:
            f.write(gzip.compress(new))
        server.process_compressed_payload(path, "127.0.0.1", CLIENT_KEY, _Req(), None)
        dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        md = server._delta_metadata(dpath)
        self.assertNotIn("optimizerSteps", md)     # never invented
        os.remove(dpath)

    def test_upload_then_aggregate_applies_the_step_scale(self):
        vec = [0.05 * (i + 1) for i in range(MODEL_SIZE)]
        self._submit(vec, opt_steps=1)             # one step where the pool expected two
        dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        stats = server._pool_delta_stats([(dpath, 1.0)])
        self.assertEqual(stats["optimizerSteps"], 1)
        self.assertEqual(stats["tokens"], 1_000_000)
        server.apply_round_aggregation([{"pool_id": "p1", "chunk_idx": 0,
                                         "deltas": [(dpath, 1.0)], "target_steps": 64, **stats}])
        applied = server.global_weights.clone()
        # A 1-million-token pool has weight 1/4 of an estimated 4-million-token round.
        expect = torch.tensor(vec, dtype=torch.float32).to(torch.bfloat16).float() * (0.25 * 2.0)
        self.assertTrue(torch.allclose(applied, expect, atol=2e-3), (applied, expect))

    def test_upload_that_needs_normalising_keeps_the_metadata(self):
        """A delta above MAX_DELTA_APPLY_NORM is rewritten on upload; the fields must survive."""
        big = [4000.0] + [0.0] * (MODEL_SIZE - 1)
        self._submit(big, opt_steps=2, accum=250)
        dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        md = server._delta_metadata(dpath)
        self.assertEqual(md["optimizerSteps"], 2)
        self.assertEqual(md["accum"], 250)
        os.remove(dpath)

    def _submit_raw(self, header_extra, base_bytes, *, compress=True):
        body = {"taskId": "task-1", "loss": 3.5, "localSteps": 500, "tokensProcessed": 10,
                "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": False,
                "engramSparseCount": 0, "crossCheckUsed": False, "deltaSchema": "embproj1", **header_extra}
        hdr = json.dumps(body).encode()
        raw = struct.pack("<I", len(hdr)) + hdr + base_bytes
        path = os.path.join(self.tmp, "payload_raw.bin")
        with open(path, "wb") as f:
            f.write(gzip.compress(raw) if compress else raw)
        return server.process_compressed_payload(path, "127.0.0.1", CLIENT_KEY, _Req(), None)

    def test_spk3_requires_capability_and_preserves_a_small_gate(self):
        from unittest.mock import patch
        from crowdgpt_server import spk3

        # A single 4096-element matrix chunk with one protected scalar in its middle.
        layout = struct.pack("<II", 2000, 1)
        chunk = np.arange(256, dtype="<u2").tobytes() + bytes(64) + struct.pack("<4e", .01, 0, 0, 0)
        matrix = struct.pack("<4sIIIII", b"SPK2", 4096, 1, 4096, 256, 256) + chunk
        with patch.multiple(spk3, MODEL=4097, COMPACT=4096, CONTROLS=1, SPAN_BYTES=8,
                            PREFIX=20, LAYOUT=hashlib.sha256(layout).hexdigest()), patch.multiple(
                server, USE_SPK3=True, MODEL_SIZE=4097, CLIENT_CODEC="sparse"):
            with self.assertRaises(server.HTTPException) as exc:
                server.get_task(_ReqSparse())
            self.assertEqual(exc.exception.status_code, 426)
            gate = np.array([1.25e-8], dtype="<f4")
            raw = spk3.pack([(2000, 1)], [gate], matrix)
            meta = dict(deltaCodec="sparse", baseCodec="sparse", baseBytes=len(raw),
                        baseCount=257, controlCodec=spk3.TAG)
            for block, overrides in [(raw, {"controlCodec": None}), (spk3.clip(raw, .5), {}),
                                     (matrix, {"baseBytes": len(matrix)})]:
                with self.assertRaises(server.HTTPException) as exc:
                    self._submit_raw({**meta, **overrides}, block)
                self.assertEqual(exc.exception.status_code, 400)
            self._submit_raw(meta, raw)
            df = server.open_delta(server.pools["p1"]["deltas"][CLIENT_KEY], 4097)
            self.assertEqual(df.base_bytes, spk3.block_bytes())
            from crowdgpt_server.krum_stream import load_sparse_vec
            indices, values = load_sparse_vec(df)
            self.assertEqual(values[indices == 2000].item(), gate.item())

    def test_sparse_upload_is_stored_sparse(self):
        """The SPK1 block is kept, not expanded: that is the whole disk win.

        A dense bf16 copy of a 657.8 M-param delta is 1.26 GB, and the old path wrote one
        as a temp file *and* a second as the final delta.  The block is stored as it arrives
        (canonicalised), and every reader downstream — norm, cross-check, aggregation —
        works from the entry list.
        """
        idx = np.array([5, 1], dtype=np.uint32)          # unsorted on purpose
        vals = torch.tensor([0.25, -0.5]).to(torch.bfloat16)
        block = (b"SPK1" + struct.pack("<II", 2, MODEL_SIZE) + idx.tobytes()
                 + vals.view(torch.int16).numpy().astype(np.uint16).tobytes())
        self._submit_raw({"deltaCodec": "sparse", "baseCodec": "sparse",
                          "baseBytes": len(block), "baseCount": 2}, block)
        dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        df = server.open_delta(dpath, MODEL_SIZE)
        self.assertEqual(df.base_codec, "sparse")
        self.assertEqual(df.base_bytes, 12 + 2 * 6)      # header + 2 entries, not MODEL_SIZE*2
        with open(dpath, "rb") as f:
            f.seek(df.base_offset)
            raw = f.read(df.base_bytes)
        count, total = struct.unpack("<II", raw[4:12])
        self.assertEqual((count, total), (2, MODEL_SIZE))
        stored_idx = np.frombuffer(raw[12:12 + count * 4], dtype=np.uint32)
        stored_val = (torch.frombuffer(bytearray(raw[12 + count * 4:]), dtype=torch.int16)
                      .view(torch.bfloat16).float())
        # canonicalised on write: ascending, so no reader has to sort again
        self.assertEqual(stored_idx.tolist(), [1, 5])
        self.assertEqual([round(float(v), 3) for v in stored_val], [-0.5, 0.25])
        # and it scatters to exactly what a dense delta would have carried
        w = torch.zeros(MODEL_SIZE)
        server.stream_add_base_delta(w, df, 1.0)
        expected = [0.0] * MODEL_SIZE
        expected[1], expected[5] = -0.5, 0.25
        self.assertEqual([round(float(x), 3) for x in w.tolist()], expected)
        self.assertAlmostEqual(server._compute_norm_server(dpath, MODEL_SIZE),
                               math.sqrt(0.5 ** 2 + 0.25 ** 2), places=3)
        os.remove(dpath)

    def test_repeated_sparse_indices_are_summed_on_write(self):
        """`index_add_` adds repeats, so the stored block and its norm must already agree.

        Otherwise a peer ships one coordinate k times: the entry-list norm (what the cap is
        computed from) stays small while the applied coordinate is k times larger.
        """
        idx = np.array([3, 3], dtype=np.uint32)
        vals = torch.tensor([1.0, 2.0]).to(torch.bfloat16)
        block = (b"SPK1" + struct.pack("<II", 2, MODEL_SIZE) + idx.tobytes()
                 + vals.view(torch.int16).numpy().astype(np.uint16).tobytes())
        self._submit_raw({"deltaCodec": "sparse", "baseCodec": "sparse",
                          "baseBytes": len(block), "baseCount": 2}, block)
        dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        df = server.open_delta(dpath, MODEL_SIZE)
        with open(dpath, "rb") as f:
            f.seek(df.base_offset)
            raw = f.read(df.base_bytes)
        count = struct.unpack("<II", raw[4:12])[0]
        self.assertEqual(count, 1)                       # one entry, summed
        md = server._delta_metadata(dpath)
        self.assertEqual(md["baseCount"], 1)
        # the recorded norm is the norm of the vector that will be applied (3.0), not of the
        # entry list it arrived as (sqrt(5) = 2.24)
        self.assertAlmostEqual(md["delta_norm"], 3.0, places=3)
        self.assertAlmostEqual(server._compute_norm_server(dpath, MODEL_SIZE), 3.0, places=3)
        os.remove(dpath)

    def test_sparse_engram_tail_survives_the_sparse_base(self):
        """A variable-length base moves the engram tail; the reader must still find it."""
        idx = np.array([5, 1], dtype=np.uint32)
        vals = torch.tensor([0.25, -0.5]).to(torch.bfloat16)
        block = (b"SPK1" + struct.pack("<II", 2, MODEL_SIZE) + idx.tobytes()
                 + vals.view(torch.int16).numpy().astype(np.uint16).tobytes())
        body = {"taskId": "task-1", "loss": 3.5, "localSteps": 500, "tokensProcessed": 10,
                "loraRank": 0, "isDelta": True, "weightFormat": "bf16", "hasEngram": True,
                "engramSparseCount": 1, "crossCheckUsed": False, "deltaCodec": "sparse",
                "baseCodec": "sparse", "baseBytes": len(block), "baseCount": 2, "deltaSchema": "embproj1"}
        hdr = json.dumps(body).encode()
        eng = np.array([3], dtype=np.uint32)
        eng_v = torch.tensor([[0.5, -0.5]], dtype=torch.float32).to(torch.bfloat16)
        raw = (struct.pack("<I", len(hdr)) + hdr + block
               + eng.tobytes() + eng_v.view(torch.int16).numpy().astype(np.uint16).tobytes())
        path = os.path.join(self.tmp, "payload_eng.bin")
        with open(path, "wb") as f:
            f.write(gzip.compress(raw))
        server.process_compressed_payload(path, "127.0.0.1", CLIENT_KEY, _Req(), None)
        dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
        df = server.open_delta(dpath, MODEL_SIZE)
        eidx, evals = server.read_engram_tail(df, ENG_DIM)
        self.assertEqual(eidx.tolist(), [3])
        self.assertTrue(torch.allclose(evals.float(), torch.tensor([[0.5, -0.5]]), atol=1e-2))
        os.remove(dpath)

    def test_a_dense_delta_is_refused_when_the_deployment_requires_sparse(self):
        """The point of the gate: 2.5 GB of disk per submission does not fit 100 clients."""
        server.CLIENT_CODEC = "sparse"
        server.DENSE_DELTA_POLICY = "reject"
        with self.assertRaises(server.HTTPException) as cm:
            self._submit([0.5] * MODEL_SIZE)
        self.assertEqual(cm.exception.status_code, 426)
        self.assertEqual(cm.exception.detail["reason"], "sparse_delta_required")
        self.assertEqual(cm.exception.detail["requires"]["deltaCodec"], "sparse")
        self.assertNotIn(CLIENT_KEY, server.pools["p1"]["deltas"])

    def test_the_task_gate_turns_away_a_client_that_cannot_ship_sparse(self):
        """Refused at /fl/task, before the client trains for half an hour."""
        server.CLIENT_CODEC = "sparse"
        server.DENSE_DELTA_POLICY = "reject"
        self.assertIsNone(server._delta_codec_gate(_ReqSparse()))
        resp = server._delta_codec_gate(_Req())
        self.assertIsNotNone(resp)
        self.assertEqual(resp.status_code, 426)
        self.assertEqual(resp.headers["X-Required-Codec"], "sparse")
        self.assertEqual(json.loads(resp.body)["reason"], "sparse_delta_required")
        # one constant rolls it back to accepting dense again
        server.CLIENT_CODEC = "off"
        self.assertIsNone(server._delta_codec_gate(_Req()))

    def test_sparse_index_out_of_range_is_rejected(self):
        idx = np.array([MODEL_SIZE], dtype=np.uint32)
        vals = torch.tensor([1.0]).to(torch.bfloat16)
        block = (b"SPK1" + struct.pack("<II", 1, MODEL_SIZE) + idx.tobytes()
                 + vals.view(torch.int16).numpy().astype(np.uint16).tobytes())
        with self.assertRaises(server.HTTPException) as cm:
            self._submit_raw({"deltaCodec": "sparse", "baseCodec": "sparse",
                              "baseBytes": len(block), "baseCount": 1}, block)
        self.assertEqual(cm.exception.status_code, 400)
        self.assertNotIn(CLIENT_KEY, server.pools["p1"]["deltas"])

    def test_unsupported_codec_is_rejected_not_banned(self):
        """ngd1 is not decoded server-side; it must be a plain 400, not a norm-check ban."""
        with self.assertRaises(server.HTTPException) as cm:
            self._submit_raw({"deltaCodec": "ngd1"}, b"NGD2" + b"\0" * 32, compress=False)
        self.assertEqual(cm.exception.status_code, 400)
        self.assertIn("Unsupported delta codec", str(cm.exception.detail))
        self.assertNotIn(CLIENT_KEY, server.pools["p1"]["deltas"])


if __name__ == "__main__":
    unittest.main()
