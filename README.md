# CrowdGPT-Server

The coordinator of [CrowdGPT](https://github.com/Vxtzq/CrowdGPT). It matches volunteer clients into pools, hands out training tasks, checks and applies the weight deltas they upload, and publishes the model to Hugging Face ([CrowdGPT/Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7)).

## How it works

A client calls `GET /fl/task` and joins a pool of two (`CROWDGPT_POOL_SIZE`) with matching backend, precision and optimizer; after 90 seconds without a strict match, looser matches are allowed. Every member of a pool gets the same data slice, seed and step count, so honest members produce nearly the same delta. Clients upload their deltas in chunks. Once a pool has all its deltas, the server compares them and queues the pool; queued pools are applied to the global model one update per pool, and the new weights are published to Hugging Face, where clients download them for their next task. A pool has 75 minutes (`CROWDGPT_POOL_COMPLETE_S`) to finish: a member that stops responding is dropped, and at the deadline the pool completes with the deltas it has, or is dissolved if it has none.

The model and the client are described in the [client repository](https://github.com/Vxtzq/CrowdGPT). The server side is explained on [Inside the server](https://crowdgpt.net/docs/inside-the-server/) and [Merging](https://crowdgpt.net/docs/merging/).

### Crowd-v1.7 unified pool

On Crowd-v1.7 the desktop PyTorch backends (CUDA, ROCm, MPS, XPU, DirectML and CPU) share one pool instead of being split by backend, GPU generation, precision, DeltaNet kernel or optimizer. Each client still trains in its own precision and kernel. `crowdgpt-v2` clients join the same pool through `CROWDGPT_UNIFIED_ENGINES`. Other engines that send `X-Client-Engine` (such as `crowdgpt-rs`), Burn backends and WebGPU browsers only pool with their own kind. `CROWDGPT_UNIFIED_POOL=0` goes back to the old per-backend matching, and `CROWDGPT_UNIFIED_ENGINES=none` keeps the unified pool to PyTorch clients. The unified pool is off on v1.6 and with `CROWDGPT_POOL_BF16=off`.

Inside the pool, peers within 4x of each other's speed (`CROWDGPT_SPEED_MATCH_MAX_RATIO`) pair at once. A bigger gap, such as a fast GPU and a CPU, waits up to 90 seconds for a closer peer before pairing anyway. The cross-check measurements behind this are in [docs/UNIFIED_POOL.md](docs/UNIFIED_POOL.md).

`/api/stats` counts active pools by precision and kernel in `matchmaking.trainingTargets` and clients per engine in `matchmaking.engines`. Verification ignores the engine header.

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

Without `CROWDGPT_ADMIN_SECRET` the `/api/admin/*` routes refuse every call, and without `HF_TOKEN` the weights are not published. A value written into `ADMIN_SECRET`, `HF_TOKEN` or `CROWDGPT_SMTP_PASSWORD` near the top of `src/crowdgpt_server/server.py` takes precedence over the environment. Keep it out of commits. The CI tests and the pre-commit hook fail when any of them has a value.

With Docker:

```bash
cp .env.example .env              # docker compose requires CROWDGPT_ADMIN_SECRET; set CROWDGPT_PUBLIC_URL for a public server
docker compose up -d --build
```

This needs Docker Compose 2.24 or newer.

[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers systemd, reverse proxies, password recovery and backups; [Run your own server](https://crowdgpt.net/docs/run-a-server/) is a shorter guide for experiments or for training a different model with your own group.

| Variable | Needed | Description |
|---|---|---|
| `CROWDGPT_ADMIN_SECRET` | Yes | Secret for the `/api/admin/*` routes |
| `HF_TOKEN` | To publish | Hugging Face write token for the weight uploads |
| `CROWDGPT_HF_PATCH_MODE` | Optional | [Verified checkpoint patches](docs/CHECKPOINT_DELTAS.md). Defaults to `paired` for v1.7 with HF uploads (keeps full weights for browser, Rust and older clients), otherwise `off`. Set `periodic` (requires client 4.56+ with patch support) or `off` to override. |
| `CROWDGPT_MIN_CLIENT_VERSION` | Optional | The highest of this setting, the saved admin minimum and (when `periodic` is enabled) the 4.56 floor applies. Periodic also requires the checkpoint diff header. The browser trainer is not held to it. |
| `CROWDGPT_MIN_WEB_CLIENT_VERSION` | Optional | Minimum `X-Client-Version` for the browser trainer (`X-Client-Backend: WEBGPU`). Off by default. |
| `CROWDGPT_PUBLIC_URL` | Public servers | URL the server gives to clients; default `http://localhost:5006` with Docker, `https://server.crowdgpt.net` otherwise |
| `CROWDGPT_TRUSTED_PROXIES` | Behind a proxy or tunnel | Address range of the proxy, so per-IP limits and bans see the real client. Bans and the per-network submission limit count an IPv4 /24 or an IPv6 /64 as one network |
| `CROWDGPT_SMTP_HOST`, `_PORT`, `_FROM`, `_USERNAME`, `_PASSWORD` | For password recovery | Mail server, see [Password recovery](docs/DEPLOYMENT.md#password-recovery) |
| `CROWDGPT_LOSS_CHECK_MODE`, `CROWDGPT_EVAL_URL` | No | External loss check and held-out evaluation; both off by default |

Pools, rounds, verification and limits are tuned with further variables read in `server.py` (`_env_int`, `_env_float`). Docker Compose passes every line of `.env` to the server. Logs go to stdout and to `server.log`, rotated at 50 MB with 5 files kept.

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

The server has its own version, `SERVER_VERSION` in `src/crowdgpt_server/server.py`, shown in `/health` and in `/api/stats` as `serverVersion`. A pull request brings a note in `changes/next/`, and after the merge a workflow bumps the version and adds the entry to [CHANGELOG.md](CHANGELOG.md), see [changes/README.md](changes/README.md). A test fails if the two don't match.

## Data on disk

A v1.7 run keeps its state in `runs/v1.7/` under `CROWDGPT_HOME` (or the working directory when unset), or in `runs/v1.7/` under `CROWDGPT_DATA_ROOT` when that is set, as in Docker. `CROWDGPT_STATE_DIR` picks another folder. A v1.6 run uses `CROWDGPT_HOME` (or the working directory) itself. Accounts and the log stay there in both cases. `CROWDGPT_MODEL_VERSION` defaults to `v1.7` and picks the run. Switching it neither moves nor deletes checkpoints. After a restart, `/api/model_info` shows which run is live in `modelVersion` and `globalStep`.

| Path | Contents |
|---|---|
| `<state>/checkpoints/` | Global model, engram, `global_state.json`, `weights_step.json` (the step the saved weights belong to) and `round_tokens.json` (round size estimate and the open round's progress) |
| `<state>/checkpoints/pending_deltas/` | Deltas waiting to be applied |
| `<state>/pending_uploads/` | Uploads in progress; dropped after 30 minutes without activity |
| `<state>/orchestrator_state.sqlite3` | Orchestrator state (`CROWDGPT_ORCHESTRATOR_DB`) |
| `users.json` | Accounts, statistics and flags |
| `server.log` | Log |

The open round, its training pools, the pools that were being cross-checked and the pools waiting to be applied are kept in `orchestrator_state.sqlite3` and come back after a restart. Clients in training keep their tasks, and a pool that was being checked is completed again. A batch that was being applied when the server stopped is not run again. The weights are saved only every few updates, so after a hard kill the server goes back to the step those weights hold (`checkpoints/weights_step.json`), logs how many updates were lost and drops the outer momentum. When no updates were lost, the open round keeps the tokens and weight it had already applied (`checkpoints/round_tokens.json`).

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
| `src/crowdgpt_server/checkpoint_diff.py` | Checkpoint patches published to Hugging Face ([docs/CHECKPOINT_DELTAS.md](docs/CHECKPOINT_DELTAS.md)) |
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

CI compiles every Python file, checks that CHANGELOG.md parses for the site and runs the whole test suite on every push and pull request.

## Security

Do not report vulnerabilities in public issues. Use GitHub's private vulnerability reporting for this repository.

## Local checks

`scripts/check.py` runs checks before you commit or push. It needs only the standard library and skips any tool that is not installed. CI has its own steps, listed under Testing, and does not run pip-audit, hadolint or trivy.

```sh
make check        # full tier
make check-fast   # fast tier, what the pre-commit hook runs
make fix          # ruff autofixes if ruff is configured, then the checks
make hooks        # use the hooks in .githooks/
```

On Windows use `.\check.cmd`, `.\check.cmd --fast` and `python scripts\check.py --install-hooks`. `python scripts/check.py --list` prints the checks.

The fast tier compiles the Python files, parses the workflows and `renovate.json`, checks that `HF_TOKEN`, `ADMIN_SECRET` and `CROWDGPT_SMTP_PASSWORD` are empty, and runs shellcheck if the repo root has shell scripts. The full tier adds pip-audit, `docker compose config`, hadolint and trivy. The test suite only runs with `--tests`.

## License

GPL-3.0. See [LICENSE](LICENSE).
