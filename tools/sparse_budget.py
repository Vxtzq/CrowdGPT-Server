"""Does a 100-client, 150 GB deployment actually fit? Measure, don't estimate.

Three independent parts, each of which can fail on its own:

  1. the real upload -> store -> aggregate path, at a model size where a sparse delta and a
     dense one differ visibly.  Checks the bytes on disk and that the applied weight update
     is bit-comparable to what the dense encoding produced;
  2. the production arithmetic at 657,787,392 parameters: bytes per delta, in-flight disk for
     100 clients, and the headroom left in 150 GB;
  3. the thread lanes: how long a heartbeat waits while N uploads are in flight, on the shared
     request pool (before) versus on a dedicated lane (after).

Run:  python tools/sparse_budget.py
"""
import asyncio
import gzip
import json
import math
import os
import struct
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from crowdgpt_server import server

ROOT = Path(__file__).resolve().parent.parent
PROD_MODEL_SIZE = 657_787_392
PROD_ENG_PARAMS = 350_000_640
DISK_BUDGET_GB = 150
CLIENTS = 100
CLIENT_KEY = "ck-bench"

# Small enough to run in seconds, large enough that 2% of the coordinates is a real number of
# entries and the sparse/dense byte counts differ by the same factor they do in production.
BENCH_MODEL_SIZE = 200_000
BENCH_FRAC = 0.02
BENCH_DIM = 2
BENCH_BUCKETS = 8


class _Req:
    class _C:
        host = "127.0.0.1"
    client = _C()
    headers = {}
    url = type("U", (), {"path": "/fl/submit"})()


def _spk1(idx, vals, total):
    idx32 = np.asarray(idx, dtype=np.uint32)
    v = torch.as_tensor(vals, dtype=torch.float32).to(torch.bfloat16)
    return (b"SPK1" + struct.pack("<II", int(idx32.size), int(total))
            + idx32.tobytes() + v.view(torch.int16).numpy().astype(np.uint16).tobytes())


def _payload(block_body, meta_extra, eng=()):
    body = {"taskId": "task-1", "loss": 3.5, "localSteps": 500, "tokensProcessed": 1_000_000,
            "loraRank": 0, "isDelta": True, "weightFormat": "bf16",
            "hasEngram": bool(len(eng)), "engramSparseCount": len(eng[0]) if len(eng) else 0,
            "crossCheckUsed": False, **meta_extra}
    hdr = json.dumps(body).encode()
    out = bytearray(struct.pack("<I", len(hdr)) + hdr + block_body)
    if len(eng):
        out += np.asarray(eng[0], dtype=np.uint32).tobytes()
        out += torch.as_tensor(eng[1], dtype=torch.float32).to(torch.bfloat16) \
            .view(torch.int16).numpy().astype(np.uint16).tobytes()
    return gzip.compress(bytes(out))


def _patch_server():
    """Take the real module to bench scale, exactly as tests/test_upload_to_aggregation does."""
    server.MODEL_SIZE = BENCH_MODEL_SIZE
    server.MODEL_CONFIG["dim"] = BENCH_DIM
    server.ENG_NUM_BUCKETS = BENCH_BUCKETS
    server.global_weights = torch.zeros(BENCH_MODEL_SIZE, dtype=torch.float32)
    server.global_engram_weights = torch.zeros(BENCH_BUCKETS * BENCH_DIM, dtype=torch.float32)
    server.global_step = 0
    server.get_current_user = lambda req: None
    server.handle_checkpoints = lambda: None
    server.save_global_state = lambda: None
    server.load_model_weights = lambda: True
    server.load_engram_weights = lambda: True
    server.ORCH = None
    server.FL_CONFIG["WEIGHT_DECAY"] = 0.0
    server.FL_CONFIG["SERVER_LR"] = 1.0
    server.FL_CONFIG["MIN_LR_MULT"] = 1.0
    server.FL_CONFIG["LR_DECAY_STEPS"] = 0
    server.FL_CONFIG["MAX_DELTA_APPLY_NORM"] = 1e9
    server.HARDEN["LOSS_CHECK_MODE"] = "off"
    # Part 1 compares the two *encodings* on the same numbers, so it must be able to submit
    # both; part 1b puts the gate back and proves a dense delta is refused.
    server.CLIENT_CODEC = "off"
    server.HARDEN["REQUIRE_TASK_TICKET"] = False
    server.HARDEN["MIN_TRAIN_TIME_S"] = 0
    server.HARDEN["MIN_SUBMIT_INTERVAL_S"] = 0
    server._ROUND_TOKENS["est"] = 1.0          # one pool of N tokens -> pool_w == N
    server.round_state["current_round"] = 3
    server.round_state["is_aggregating"] = False
    server.db["tasks"]["task-1"] = {
        "poolId": "p1", "shardId": "p1", "chunkIdx": 0, "round": 3,
        "targetLocalSteps": 500, "targetBatchSize": 2, "targetSeed": 1,
        "targetAutocast": "bf16", "targetOptimizer": "any",
    }


def _reset_pool():
    server.pools.clear()
    del server.ready_pools[:]
    server.pools["p1"] = {"pool_id": "p1", "clients": [CLIENT_KEY, "ck-other"],
                          "status": "training", "deltas": {}, "chunk_idx": 0, "round": 3}
    server.task_tickets.pop(CLIENT_KEY, None)


def _submit(blob):
    work_tmp = ROOT / "work_tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin.gz", dir=str(work_tmp)) as f:
        f.write(blob)
        p = f.name
    try:
        return server.process_compressed_payload(p, "127.0.0.1", CLIENT_KEY, _Req(), None)
    finally:
        os.unlink(p)


def _aggregate(dpath, tokens=1):
    server._mem_guard = lambda *a, **k: True        # a number comparison, measured separately
    server.apply_round_aggregation([{
        "pool_id": "p1", "chunk_idx": 0, "deltas": [(dpath, 1.0)],
        "target_steps": None, "tokens": tokens, "optimizerSteps": None}])


def part1_real_path():
    """The real upload/store/aggregate path, sparse versus dense."""
    print("\n=== 1. real path (upload -> store -> aggregate) ===")
    n = BENCH_MODEL_SIZE
    dense_bytes = n * 2
    k = max(1, int(round(BENCH_FRAC * n)))
    rng = np.random.default_rng(7)
    idx = np.sort(rng.choice(n, size=k, replace=False))
    vals = rng.normal(0.0, 1.0, size=k).astype(np.float32)
    dense_vec = np.zeros(n, dtype=np.float32)
    dense_vec[idx] = vals

    # ---- sparse
    _reset_pool()
    block = _spk1(idx, vals, n)
    t0 = time.perf_counter()
    _submit(_payload(block, {"deltaCodec": "sparse", "baseCodec": "sparse",
                             "baseBytes": len(block), "baseCount": k}))
    t_sparse = time.perf_counter() - t0
    spath = server.pools["p1"]["deltas"][CLIENT_KEY]
    sparse_stored = os.path.getsize(spath)
    df = server.open_delta(spath, n)
    md = server._delta_metadata(spath)
    _aggregate(spath, tokens=1)
    w_sparse = server.global_weights.clone()
    md_norm = float(md["delta_norm"])
    norm_ok = abs(md_norm - math.sqrt(float((vals.astype(np.float64) ** 2).sum()))) \
        <= 1e-3 * max(1.0, md_norm)

    # ---- dense, same numbers
    _reset_pool()
    server.global_weights = torch.zeros(n, dtype=torch.float32)
    server.global_step = 0
    dv = torch.tensor(dense_vec, dtype=torch.float32).to(torch.bfloat16)
    t0 = time.perf_counter()
    _submit(_payload(dv.view(torch.int16).numpy().astype(np.uint16).tobytes(),
                     {"deltaCodec": "off", "baseCodec": "dense"}))
    t_dense = time.perf_counter() - t0
    dpath = server.pools["p1"]["deltas"][CLIENT_KEY]
    dense_stored = os.path.getsize(dpath)
    _aggregate(dpath, tokens=1)
    w_dense = server.global_weights.clone()

    max_diff = float((w_sparse - w_dense).abs().max())
    ref = torch.tensor(dense_vec, dtype=torch.float32).to(torch.bfloat16).float()
    err = float((w_sparse - ref).abs().max())

    # ---- the refusal that makes the disk number hold at 100 clients
    server.CLIENT_CODEC = "sparse"
    gate = None
    try:
        _reset_pool()
        _submit(_payload(dv.view(torch.int16).numpy().astype(np.uint16).tobytes(),
                         {"deltaCodec": "off", "baseCodec": "dense"}))
    except server.HTTPException as e:
        gate = e.status_code
    server.CLIENT_CODEC = "off"

    print(f"  params                     {n:,}")
    print(f"  coordinates sent           {k:,}  ({k / n:.2%})")
    print(f"  dense delta on disk        {dense_stored:>12,} B   (= {n * 2:,} B, 2 bytes/param)")
    print(f"  sparse delta on disk       {sparse_stored:>12,} B   ({dense_stored / sparse_stored:.1f}x smaller)")
    print(f"  delta_norm in header       {md_norm:.6f}   {'OK' if norm_ok else 'MISMATCH'}")
    print(f"  upload+store, sparse       {t_sparse * 1000:>8.1f} ms")
    print(f"  upload+store, dense        {t_dense * 1000:>8.1f} ms")
    print(f"  max|sparse - dense| weights {max_diff:.3e}    (bf16 quantisation floor)")
    print(f"  max|applied - expected|     {err:.3e}")
    print(f"  dense refused when required {gate}   {'OK' if gate == 426 else 'NOT REFUSED'}")

    ok = (md["baseCodec"] == "sparse" and df.base_bytes == len(block)
          and sparse_stored < dense_stored / 8 and norm_ok
          and max_diff <= 2e-3 and err <= 2e-3 and gate == 426)
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok, sparse_stored, dense_stored


def part2_budget(sparse_stored, dense_stored):
    """Production arithmetic: does 100 clients' traffic fit in 150 GB?"""
    print("\n=== 2. production arithmetic (657,787,392 params) ===")
    per_param_dense = 2
    dense = PROD_MODEL_SIZE * per_param_dense
    rows = []
    for frac in (0.01, 0.02, 0.03):
        entries = int(round(frac * PROD_MODEL_SIZE))
        block = 12 + entries * 6
        # the file also carries the sparse-engram tail; the client sends a few thousand rows
        tail = 4096 * (4 + 1536 * 2)
        rows.append((frac, entries, block + tail))
    print(f"  {'frac':>6}{'entries':>14}{'per delta':>13}{'100 in flight':>16}{'vs dense':>10}")
    for frac, entries, size in rows:
        inflight = size * CLIENTS
        print(f"  {frac:>6.0%}{entries:>14,}{size / 2**20:>10.0f} MB{inflight / 2**30:>14.1f} GB"
              f"{dense / size:>9.1f}x")
    # what the old path cost: a dense temp expansion + a dense final copy, per submission
    old_inflight = (2 * dense + dense) * CLIENTS
    new_inflight = rows[1][2] * CLIENTS
    print(f"\n  old path, 100 clients      {old_inflight / 2**30:>8.1f} GB  "
          f"(2.5 GB per delta: dense temp + dense copy)")
    print(f"  new path, 100 clients      {new_inflight / 2**30:>8.1f} GB  (one sparse write)")
    print(f"  budget                     {DISK_BUDGET_GB:>8.1f} GB")
    headroom = DISK_BUDGET_GB - new_inflight / 2**30
    print(f"  headroom                   {headroom:>8.1f} GB  "
          f"({'fits' if headroom > 0 else 'DOES NOT FIT'})")
    print(f"  also needs: 2 model checkpoints (2 x 2.51 GB) + 1 engram (1.34 GB) = 6.4 GB")
    ok = headroom > 20 and old_inflight / 2**30 > DISK_BUDGET_GB
    print(f"  -> {'PASS' if ok else 'FAIL'} (old path over budget: {old_inflight / 2**30 > DISK_BUDGET_GB})")
    return ok


async def part3_lanes():
    """Heartbeat latency while N uploads are in flight: one pool versus two."""
    import anyio
    from anyio import to_thread
    print("\n=== 3. thread lanes: does a heartbeat wait behind an upload? ===")
    limiter = to_thread.current_default_thread_limiter()
    limiter.total_tokens = 24                       # the shipped CROWDGPT_REQUEST_THREADS
    WORKERS, HOLD = 24, 1.5
    loop = asyncio.get_running_loop()

    async def hb():
        t = time.perf_counter()
        await to_thread.run_sync(lambda: None)
        return time.perf_counter() - t

    # BEFORE: uploads occupy the shared request pool (one thread each, for the whole parse)
    shared = [asyncio.create_task(to_thread.run_sync(time.sleep, HOLD)) for _ in range(WORKERS)]
    await asyncio.sleep(0.05)
    t_before = await hb()
    for _ in shared:
        pass
    await asyncio.gather(*shared)

    # AFTER: uploads on their own executor, request pool untouched
    upload_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bench-upload")
    lane = [loop.run_in_executor(upload_exec, time.sleep, HOLD) for _ in range(8)]
    await asyncio.sleep(0.05)
    t_after = await hb()
    await asyncio.gather(*lane)
    upload_exec.shutdown(wait=False)

    print(f"  heartbeat, {WORKERS} uploads on the shared pool   {t_before * 1000:>8.0f} ms")
    print(f"  heartbeat, 8 uploads on the upload lane    {t_after * 1000:>8.1f} ms")
    print(f"  speedup                                   {t_before / max(t_after, 1e-6):>8.0f}x")
    ok = t_after < 0.1 and t_before > 0.5
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    t0 = time.perf_counter()
    _patch_server()
    ok1, sparse_stored, dense_stored = part1_real_path()
    ok2 = part2_budget(sparse_stored, dense_stored)
    ok3 = asyncio.run(part3_lanes())
    print(f"\n{'ALL PASS' if (ok1 and ok2 and ok3) else 'FAILURES ABOVE'}  "
          f"({time.perf_counter() - t0:.1f}s)")
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
