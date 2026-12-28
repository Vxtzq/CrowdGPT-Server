# CrowdGPT-Server

The coordinator of [CrowdGPT](https://github.com/Vxtzq/CrowdGPT). It matches volunteer clients into pools, hands out training tasks, checks and applies the weight deltas they upload, and publishes the model to Hugging Face ([CrowdGPT/Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7)).

**Upgrading to server 3.7** — Python and Docker Compose default to Crowd-v1.7 when `CROWDGPT_MODEL_VERSION` is missing or blank. Set it to `v1.6` before starting if you intend to continue the legacy run. Keep the same persistent storage and any existing path overrides. The default v1.7 state lives under `runs/v1.7` in the data root or server directory. Verify `modelVersion` and `globalStep` at `/api/model_info` after restart. The version switch does not migrate or erase checkpoints.

## How it works

A client calls `GET /fl/task` and joins a pool of two (`CROWDGPT_POOL_SIZE`) with matching backend, precision and optimizer; after 90 seconds without a strict match, looser matches are allowed. Every member of a pool gets the same data slice, seed and step count, so honest members produce nearly the same delta. Clients upload their deltas in chunks. Once a pool has all its deltas, the server compares them and queues the pool; queued pools are applied to the global model one update per pool, and the new weights are published to Hugging Face, where clients download them for their next task. A pool has 75 minutes (`CROWDGPT_POOL_COMPLETE_S`) to finish: a member that stops responding is dropped, and at the deadline the pool completes with the deltas it has, or is dissolved if it has none.

The model and the client are described in the [client repository](https://github.com/Vxtzq/CrowdGPT). The server side is explained on [Inside the server](https://crowdgpt.net/docs/inside-the-server/) and [Merging](https://crowdgpt.net/docs/merging/).

### Crowd-v1.7 unified pool matching

By default on Crowd-v1.7 (`CROWDGPT_UNIFIED_POOL=1`, disabled on v1.6 or when `CROWDGPT_POOL_BF16=off`), desktop PyTorch backends (`CUDA`, `ROCM`, `MPS`, `XPU`, `DIRECTML`, `CPU` with no custom `X-Client-Engine`) and explicitly allowlisted external engines (`CROWDGPT_UNIFIED_ENGINES`, defaulting to `crowdgpt-v2` on `v1.7` across `CUDA`, `ROCM`, `VULKAN`, `METAL`, `CPU`) match in a single unified pool instead of splitting by backend, GPU architecture, precision, DeltaNet kernel, compilation state, or optimizer. Pool targets stay native (`targetAutocast="any"`, `targetOptimizer="any"`, `targetDeltaNetKernel="auto"`), and the server resolves each client's task payload to its own advertised precision and DeltaNet kernel (`bf16`/`fp32`, `fla`/`torch`, or `any`/`auto` on MPS to preserve `bf16_acts`), eliminating forced BF16→FP32, FLA→Torch, and AdamW8bit→FP32 downgrades with zero client upgrade required. See [docs/UNIFIED_POOL.md](docs/UNIFIED_POOL.md) for the full cross-vendor, cross-generation, cross-precision, cross-optimizer, and cross-engine (`crowdgpt-v2`) SPK3 verification data.

Peers within `CROWDGPT_SPEED_MATCH_MAX_RATIO` (default `4.0`) of each other's native throughput pair immediately (preferring `<= 2x` measured peers in FIFO order). Extreme speed mismatches (for example a datacenter GPU and a CPU, or any GPU/CPU mismatch) hold up to `CROWDGPT_MATCH_FALLBACK_S` (90 s) for a closer-speed peer before pairing anyway so slow nodes never starve, and the speed hold turns off near round end or once either side reaches starvation. Same-actor anti-Sybil checks, Engram matching, Burn (`BURN-*`) backends, unlisted `X-Client-Engine` isolation (`crowdgpt-rs`), and WebGPU browser isolation remain strictly enforced with their legacy pool targets.

Set `CROWDGPT_UNIFIED_POOL=0` to revert immediately to the legacy per-backend/per-generation matching policy (where `CROWDGPT_V17_FAST_WAIT_S` and `CROWDGPT_V17_PEER_GRACE_S` protect BF16/FLA pairs from forced downgrades), or `CROWDGPT_UNIFIED_ENGINES=none` to restrict unified pooling to PyTorch clients only.

In `/api/stats`, `matchmaking.trainingTargets` counts active pools by assigned precision and kernel (`any-auto` for unified v1.7 pools). The hardware breakdown counts each client under its own backend, precision, and GPU family. For v1.7, `pool_start` includes `deltaNetKernel`, `bf16Capable`, `flaCapable` and `bf16FlaCapable`.

Clients that send `X-Client-Engine` (`crowdgpt-rs`, `crowdgpt-v2`, etc.) are counted per engine in `matchmaking.engines`, and `pool_start` events carry an `engines` field when a member sent one. The name before the slash is part of the hardware signature, so unlisted engines (such as `crowdgpt-rs`) only pool with clients running the same program, while engines explicitly listed in `CROWDGPT_UNIFIED_ENGINES` (default `crowdgpt-v2` on v1.7) participate in the unified pool. The Python client and Burn send no header and behave as before. Verification ignores the header.

## Requirements

- Python 3.11 or 3.12 (the Docker image uses `python:3.12-slim`).
- The packages in `requirements.txt`: FastAPI, Uvicorn, PyTorch, NumPy, slowapi, huggingface_hub, safetensors, cryptography, requests and psutil.
- Free disk: the server refuses new tasks below 10 GB and new uploads below 4 GB.

## Run

```bash
git clone https://github.com/Vxtzq/CrowdGPT-Server.git
cd CrowdGPT-Server
pip install -r requirements.txt
pip install -e .
export CROWDGPT_ADMIN_SECRET=$(openssl rand -hex 32)
export HF_TOKEN=...               # Hugging Face write token, needed to publish the weights
crowdgpt-server                   # listens on 0.0.0.0:5006; state is kept in the current directory
```

Without `CROWDGPT_ADMIN_SECRET` the `/api/admin/*` routes refuse every call, and without `HF_TOKEN` the weights are not published. A value written into `ADMIN_SECRET`, `HF_TOKEN` or `CROWDGPT_SMTP_PASSWORD` near the top of `src/crowdgpt_server/server.py` takes precedence over the environment. Keep it out of commits: the CI tests and the pre-commit hook fail when any of them has a value.

With Docker:

```bash
cp .env.example .env              # docker compose requires CROWDGPT_ADMIN_SECRET and CROWDGPT_PUBLIC_URL
docker compose up -d --build
```

[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers systemd, reverse proxies, password recovery and backups; [Run your own server](https://crowdgpt.net/docs/run-a-server/) is a shorter guide for experiments or for training a different model with your own group.

| Variable | Needed | Description |
|---|---|---|
| `CROWDGPT_ADMIN_SECRET` | Yes | Secret for the `/api/admin/*` routes |
| `HF_TOKEN` | To publish | Hugging Face write token for the weight uploads |
| `CROWDGPT_HF_PATCH_MODE` | Optional | [Verified checkpoint patches](docs/CHECKPOINT_DELTAS.md). Defaults to `paired` for v1.7 with HF uploads (keeps full weights for browser, Rust and older clients), otherwise `off`. Set `periodic` (requires client 4.56+ with patch support) or `off` to override. |
| `CROWDGPT_MIN_CLIENT_VERSION` | Optional | The highest of this setting, the saved admin minimum and (when `periodic` is enabled) the 4.56 floor applies. Periodic also requires the checkpoint diff header. |
| `CROWDGPT_PUBLIC_URL` | Public servers | URL the server gives to clients; default `https://server.crowdgpt.net` |
| `CROWDGPT_TRUSTED_PROXIES` | Behind a proxy or tunnel | Address range of the proxy, so per-IP limits and bans see the real client |
| `CROWDGPT_SMTP_HOST`, `_PORT`, `_FROM`, `_USERNAME`, `_PASSWORD` | For password recovery | Mail server, see [Password recovery](docs/DEPLOYMENT.md#password-recovery) |
| `CROWDGPT_LOSS_CHECK_MODE`, `CROWDGPT_EVAL_URL` | No | External loss check and held-out evaluation; both off by default |

Pools, rounds, verification and limits are tuned with further variables read in `server.py` (`_env_int`, `_env_float`). Logs go to stdout and to `server.log`, rotated at 50 MB with 5 files kept.

## API

Routes used by the client:

| Route | Purpose |
|---|---|
| `GET /fl/task` | Join matchmaking and get a task |
| `GET /fl/heartbeat` | Keep-alive; with `taskId`, reports whether the task still exists |
| `GET /fl/round_status` | Current round, timing and pool counts |
| `POST /fl/submit/init`, `/fl/submit/chunk`, `/fl/submit/finalize` | Chunked delta upload |
| `POST /auth/register`, `POST /auth/login`, `GET /auth/me`, `POST /auth/logout` | Accounts |
| `POST /auth/forgot-password`, `GET`/`POST /auth/reset-password` | Password recovery |
| `GET /api/stats`, `/api/leaderboard`, `/api/leaderboard/daily`, `/api/model_info`, `/api/public_log` | Public statistics |

`GET /health` is there for uptime monitors. Routes under `/api/admin/` require the admin secret.

## Versions

The server has its own version, `SERVER_VERSION` in `src/crowdgpt_server/server.py`, shown in `/health` and in `/api/stats` as `serverVersion`. Every merge into main bumps it and adds an entry at the top of [CHANGELOG.md](CHANGELOG.md), and a test fails if the two don't match.

## Data on disk

A v1.7 run keeps its state in `runs/v1.7/` under `CROWDGPT_HOME` (or the working directory when unset), or in `runs/v1.7/` under `CROWDGPT_DATA_ROOT` when that is set, as in Docker. `CROWDGPT_STATE_DIR` picks another folder. A v1.6 run uses `CROWDGPT_HOME` (or the working directory) itself. Accounts and the log stay there in both cases.

| Path | Contents |
|---|---|
| `<state>/checkpoints/` | Global model, engram and `global_state.json` |
| `<state>/checkpoints/pending_deltas/` | Deltas waiting to be applied |
| `<state>/pending_uploads/` | Uploads in progress; dropped after 30 minutes without activity |
| `<state>/orchestrator_state.sqlite3` | Orchestrator state (`CROWDGPT_ORCHESTRATOR_DB`) |
| `users.json` | Accounts, statistics and flags |
| `server.log` | Log |

The open round, its training pools and the pools waiting to be applied are kept in `orchestrator_state.sqlite3` and come back after a restart, so clients in training keep their tasks. A batch that was being applied when the server stopped is not run again.

## Project structure

| Path | Contents |
|---|---|
| `src/crowdgpt_server/` | The `crowdgpt_server` package (installed with `pip install -e .`, run with `crowdgpt-server`) |
| `src/crowdgpt_server/server.py` | The coordinator: HTTP API, matchmaking, verification, aggregation and publishing |
| `src/crowdgpt_server/orchestrator/` | Persistent state, admission, scheduling and audit records |
| `src/crowdgpt_server/pool_policy.py` | Pool size and matchmaking policy |
| `src/crowdgpt_server/adaptive_replication.py` | BOINC-style adaptive pairing rates and CPU statistical guardrails for solo pools |
| `src/crowdgpt_server/solo_check.py` | Acceptance of a submission by its effect on the loss |
| `src/crowdgpt_server/krum_stream.py`, `spk3.py` | Streaming delta aggregation, SPK3 control deltas and Krum (reference implementation; a deployment can replace it) |
| `src/crowdgpt_server/outer_step.py`, `anchor_step.py`, `anchor_runtime.py` | Outer optimizer step and the optional server-side anchor step |
| `src/crowdgpt_server/token_wsd.py` | Token-based client LR warmup-stable-decay schedule |
| `src/crowdgpt_server/paths.py` | State directory resolution (`CROWDGPT_HOME`, else working directory) |
| `src/crowdgpt_server/public_log.py` | Public event log and loss history |
| `src/crowdgpt_server/password_recovery.py`, `password_recovery.html` | Password reset by e-mail |
| `deploy/` | systemd unit |
| `docs/` | Deployment guide and design notes |
| `tools/` | Evaluation service and helper scripts |
| `tests/` | Test suite |

## Testing

```bash
pip install -r requirements.txt
pip install -e ".[test]"
python -m pytest
```

CI compiles `src/crowdgpt_server/server.py` and runs the tests on every push and pull request.

## Security

Do not report vulnerabilities in public issues. Use GitHub's private vulnerability reporting for this repository.

## Local checks (before committing)

The same checks CI runs (`.github/workflows/checks.yml`) can run locally via the
stdlib-only runner `scripts/check.py`. Missing tools **SKIP** locally (named in
the output) while CI stays authoritative; `PASS`/`FAIL`/`SKIP` are the per-check
results.

macOS/Linux:

```sh
make check        # full tier
make check-fast   # pre-commit tier
make fix          # safe ruff autofixes if configured, then checks
make hooks        # install tiered git hooks (.githooks/)
```

Windows:

```bat
.\check.cmd
.\check.cmd --fast
python scripts\check.py --install-hooks
```

Cross-platform direct form: `python scripts/check.py [--fast|--fix|--list|--tests]`
(`--list` prints every check and exits without running them).

Fast tier: `py_compile` (`src/crowdgpt_server/server.py`), `yaml_parse` (workflows +
`renovate.json`), `secret_literals` (`HF_TOKEN`, `ADMIN_SECRET` and `CROWDGPT_SMTP_PASSWORD` are empty in
what you commit), `shellcheck` (only if `*.sh` files exist in the repo root; listed as
`absent` when none do).
Full tier adds: `pip_audit` (`requirements.txt`), `docker_compose_config`,
`hadolint`, `trivy_fs`.
The unittest suite is opt-in only: server suite excluded by default (red baseline); pass --tests to run anyway.

## License

GPL-3.0. See [LICENSE](LICENSE).
