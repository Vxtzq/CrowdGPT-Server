# Canary Server Mode (Single-Process Multi-Track)

Canary Server Mode lets a single `crowdgpt-server` container run one live **canonical** training run (for example `Crowd-v1.7`) alongside one or more **experimental candidate tracks** (for example `Crowd-v1.8` candidates), routing a configurable slice of solo training tasks (default **10%**) to candidates and promoting a winning candidate to canonical with one atomic admin call.

## Design Goals & Guardrails

1. **Zero Risk to Canonical (`v1.7`):**
   - Each canary track keeps its checkpoints, outer momentum, dataset cursor, `SoloRefStats`, `PublicLog`, and pending deltas strictly isolated under `<CANARY_ROOT>/tracks/<track_id>/` (`/data/runs/canary/tracks/<track_id>/` in Docker).
   - Canary `hfRepoId` is validated to differ from canonical `HF_REPO_ID` and from every non-retired sibling track.
   - Canary submissions never touch canonical weights, step, round state, matchmaking pools, `_ADAPTIVE_REF`, or canonical `PUB` loss history.
   - Total active canary `trafficShare` is capped at `<= 0.50` so canonical always retains at least 50% of the fleet until an explicit promotion.

2. **Single-Container Memory Budget (`0 MB` Idle Weight RAM):**
   - Unlike the canonical run, canary tracks **never hold model/engram tensors resident in RAM**.
   - Initialization (`stream_init_weights_to_file`, `stream_init_engram_to_file`, or `clone_canonical`) streams directly to disk in 16 MiB bands (`4,194,304` float32 elements).
   - Aggregation (`apply_deltas_disk_banded`, `apply_engram_tails_disk`) acquires `_apply_lock` (serialized with canonical aggregation so memory never stacks), streams `model_latest.bin`, `outer_momentum.f32`, and incoming dense/SPK1/SPK2/SPK3 deltas into atomic `.tmp` files (`< 80 MB` peak RAM for a 1.01B model), checks pre/post global norm sanity (`0.70–1.50`), commits atomically via `os.replace`, and evicts page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`.

3. **Explicit Solo-Client Routing (Zero Small-Pool Starvation):**
   - At 10% of a ~40-GPU fleet (~4 GPUs), paired matchmaking pools would starve. Every canary task activates immediately with **`poolSize = 1` (solo)**.
   - To keep experimental runs Sybil-resistant without cross-check pairs, only **authenticated, non-banned, solo-eligible** volunteers can receive canary leases:
     - Accounts already graduated to solo under `adaptive_replication` (`adaptive_must_pair == False`, `pairing_rate < 1.0`),
     - Admin-designated power users, or
     - Accounts explicitly pinned via `/api/admin/canary/pin` (for operator testing).
   - Legacy clients that do not advertise the track's `modelVersion` in `X-Client-Model-Versions`, anonymous clients, and ungraduated accounts remain 100% on canonical.

4. **Sticky Leases, Anti-Reroll & Heartbeat Coherence:**
   - The CrowdGPT client calls `GET /fl/round_status` first (`wait_for_round`), starts `HeartbeatManager` pinned to `rs["current_round"]`, and then calls `GET /fl/task`.
   - Canary routing is therefore decided at `GET /fl/round_status` and held in a **sticky lease** for `leaseTasks` consecutive solo tasks (default `5`, TTL `4 h`):
     - Amortizes the ~2 GB weight download even when deployed clients keep `MAX_CACHED_REVISIONS = 1`.
     - Uses the exact Markov steady-state grant probability `p = f_eff / (f_eff + K * (1 - f_eff))` plus a concurrency cap `ceil(fleet_size * traffic_share)`.
     - Records a sticky canonical hold on a canonical roll (cleared when the canonical task finishes) so repeated `/fl/round_status` polls during cooldown never re-roll or inflate traffic share.
   - Each canary track uses a **disjoint round-number namespace** (`ordinal * 100_000 + local_round`), guaranteeing that `HeartbeatManager` immediately notices lease changes (pause, retire, promote) without ever colliding with canonical round numbers.

5. **Distinct-User Solo Statistical Gate & Volunteer Credits:**
   - Because canary tracks have no paired pools, `SoloRefStats` calibrates norm-rate and 16-band layer-norm profile envelopes across **distinct trusted users** (at most one active calibration slot per `user_id` in the rolling window).
   - Rejected solo deltas are discarded, revoke the client's canary lease, and call `adaptive_replication.record_violation(...)` on the account (returning them to paired spot-checks on canonical).
   - Accepted solo deltas credit the volunteer's shared `users.json` leaderboard (`totalTokens`, `totalSteps`, `contributions`, `canary_contributions`, and daily stats) without inflating paired `consecutive_valid`.

## Operator Workflow

Canary Server Mode **starts disabled by default** (when `CROWDGPT_CANARY_ENABLED` is unset), so deploying the server introduces zero canary traffic until an operator explicitly turns it on. Stage tracks first, then enable Canary mode live via `POST /api/admin/canary/enabled?enabled=true` (persisted in `registry.json` across restarts; once saved, an explicit `registry.json` `"enabled"` value takes precedence on restart unless `CROWDGPT_CANARY_ENABLED=0` is set, which acts as a hard env kill-switch blocking API enablement):

```bash
curl -fsS -X POST "https://node.example/api/admin/canary/enabled?enabled=true" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET"
```

### 1. Create a `v1.8` Candidate Track (10% Solo Traffic)

```bash
curl -fsS -X POST "https://node.example/api/admin/canary/tracks" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{
    "trackId": "v1.8-normuon-zpd",
    "label": "Crowd-v1.8 NorMuon + ZPD6",
    "modelVersion": "v1.8",
    "basePreset": "v1.7",
    "modelConfig": {
      "architecture": "CrowdV18",
      "innerOptimizer": "normuon",
      "zpdWindow": 6
    },
    "hfRepoId": "CrowdGPT/Crowd-v1.8-cand1",
    "initMode": "ln_identity",
    "trafficShare": 0.10,
    "leaseTasks": 5,
    "targetLr": 0.0004,
    "targetLocalSteps": 500,
    "minAggDeltas": 4
  }'
```

For a server-side shadow experiment on existing `v1.7` clients (for example testing a different outer step or LR schedule without requiring a client update), set `"modelVersion": "v1.7"` and `"initMode": "clone_canonical"`.

### 2. Optional: Pin Your Own Account for Private Smoke Testing First

Create the track with `"status": "paused"` or `"trafficShare": 0.0`, pin your own account, verify a few tasks end-to-end, then raise `"trafficShare": 0.10` and `"status": "active"`:

```bash
curl -fsS -X POST "https://node.example/api/admin/canary/pin?target=user:<uuid>&track_id=v1.8-normuon-zpd" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET"
```

### 3. Monitor Head-to-Head Progress & Trigger Held-Out Eval

```bash
# Public side-by-side summary (canonical vs all canary tracks)
curl -fsS "https://node.example/api/canary/status"

# Per-track loss curves & events
curl -fsS "https://node.example/api/canary/tracks/v1.8-normuon-zpd/loss_history"
curl -fsS "https://node.example/api/canary/tracks/v1.8-normuon-zpd/public_log"

# Run held-out evaluator sidecar on the track's disk checkpoint
curl -fsS -X POST "https://node.example/api/admin/canary/eval/v1.8-normuon-zpd" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET"
```

### 4. Tune Traffic Live or Pause/Retire a Losing Candidate

```bash
curl -fsS -X PATCH "https://node.example/api/admin/canary/tracks/v1.8-normuon-zpd" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"trafficShare": 0.20, "leaseTasks": 6}'

# Retire a losing track (pass ?purge_files=true to reclaim disk once in-flight tasks finish)
curl -fsS -X DELETE "https://node.example/api/admin/canary/tracks/v1.8-loser" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET"
```

### 5. Promote a Winning Candidate to Canonical

```bash
curl -fsS -X POST "https://node.example/api/admin/canary/promote" \
  -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{
    "trackId": "v1.8-normuon-zpd",
    "pushHf": true,
    "retireOtherCanaries": true
  }'
```

Promotion atomically:
1. Flushes any queued canary deltas and flushes the outgoing canonical (`v1.7`) checkpoint cleanly to disk.
2. Rebinds canonical state paths, `ORCH`, `PUB`, `MODEL_VERSION`, `MODEL_CONFIG`, `HF_REPO_ID`, and resident `global_weights` / `global_engram_weights` under `_apply_lock -> pool_lock -> shard_lock -> weights_lock`.
3. Persists `<CANARY_ROOT>/canonical_override.json` so container restarts automatically boot into the promoted run as canonical (set `CROWDGPT_IGNORE_CANONICAL_PROMOTION=1` only for an emergency manual rollback).
4. Shifts all capable clients onto the newly-canonical run with full unified pooling and adaptive replication, while older clients lacking the promoted `modelVersion` receive HTTP `426` (`X-Required-Model-Version`) to auto-update cleanly.

## Client Protocol Contract (for `v1.8` Clients)

Existing `v1.7` clients require **zero changes** to stay safely on `v1.7` (or to participate in a `modelVersion: "v1.7"` canary). To participate in `v1.8` candidate tracks, a client release should:

1. **Advertise supported versions** in `X-Client-Model-Versions` on both `/fl/round_status` and `/fl/task` (already sent by `rounds.py` and `client_headers.py`):
   ```
   X-Client-Model-Versions: v1.6,v1.7,v1.8
   ```
   Optionally advertise fine-grained capabilities in `X-Client-Capabilities: normuon,zpd6` if a candidate requires specific training features via `requiredCapabilities`.
2. **Dispatch model & inner optimizer from `/fl/task` metadata** (`modelVersion` and `modelConfig`) per round. Because `run_single_round_wrapper` constructs a fresh model per round, switching between `v1.7` and `v1.8` across rounds is naturally isolated.
3. **Preserve `taskId` across all lifecycle calls** (`/fl/heartbeat?taskId=...`, `/fl/task/release?taskId=...`, `/fl/submit/init`, `/fl/submit/finalize`, `/fl/submit/status`) — already implemented in `Vxtzq/CrowdGPT`.
4. **Recommended cache optimization (non-blocking):** Bumping `MAX_CACHED_REVISIONS` from `1` to `2` in `crowdgpt/client/transfer/hf_cache.py` lets a volunteer keep both canonical `v1.7` and a canary `v1.8` checkpoint warm on disk when transitioning between leases. Sticky leases (`leaseTasks = 5`) already prevent per-task re-downloads even with `MAX_CACHED_REVISIONS = 1`.
