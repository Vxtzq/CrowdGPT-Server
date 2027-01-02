# Orchestrator modules and durable state (P1.1)

`server.py` still does matchmaking, cross-checks and aggregation itself. It
writes what has to survive a restart, and the signed records, through a small
HTTP-free package.

Paths are relative to `src/crowdgpt_server/`.

| Module | Responsibility |
|---|---|
| `orchestrator/state.py` | SQLite connection, WAL mode, schema, transactions, event log |
| `orchestrator/admission.py` | issue / inspect / consume / expire tickets |
| `orchestrator/scheduling.py` | rounds, pools, membership, pool statistics |
| `orchestrator/submission.py` | upload bookkeeping and idempotent submissions |
| `orchestrator/verification.py` | one verdict per submission, with evidence |
| `orchestrator/publication.py` | append-only round publications + JSONL mirror |
| `orchestrator/service.py` | `Orchestrator` facade that wires the services |
| `orchestrator/identity.py`, `nodes.py` | node key, node registry with key rotation |
| `orchestrator/records.py`, `audit.py` | canonical signed round records, Merkle roots (ng protocol tree; published rounds carry `merkle`, 1 for rounds from older servers), audit view |
| `orchestrator/objects.py` | presigned object store (`LocalObjectStore`) |
| `orchestrator/leaderboard.py`, `proposals.py` | verified ledger, proposals and votes |
| `orchestrator/receipts.py`, `fingerprints.py`, `validation.py` | signed step receipts, activation fingerprints, sampled replay |
| `orchestrator/adversarial.py` | small plausibility checks (loss, same origin) |
| `orchestrator/compression.py` | the `NGD1`/`NGD2` 1-bit codec (see P6.5) |
| `orchestrator/domain.py` | plain view objects shared by the services |

No module imports FastAPI. `tests/test_orchestrator_modules.py` asserts that in
a subprocess (`fastapi` must not appear in `sys.modules`) and exercises every
service directly.

## Storage

Default path: `orchestrator_state.sqlite3` in the run's state directory
(`runs/v1.7/` on v1.7, the server's base directory on v1.6, see
[DEPLOYMENT.md](DEPLOYMENT.md#what-lives-where)); override with
`CROWDGPT_ORCHESTRATOR_DB`. The database runs in WAL mode with
`synchronous=NORMAL` and a 5 s busy timeout. One connection is shared through a
re-entrant lock, which is sufficient for the current single-process
orchestrator; P3 replaces it with one writer per node.

Tables: `rounds`, `pools`, `pool_members`, `tickets`, `uploads`,
`submissions`, `verifications`, `publications`, `events`, `schema_meta`.

`submissions.content_sha256` is `UNIQUE`: retrying the same content returns the
original row instead of creating a second submission. `publications.round` is a
primary key: the first published record for a round wins, and the JSONL mirror
is appended only when the row was actually inserted.

## Server integration

At import, `server.py` opens the store and mirrors the mutations that matter
after a restart:

- ticket issue/consume → `admission`
- round creation and close, force-end, participating-client set → `scheduling`
- pool create/join/activate/status/remove → `scheduling`
- accepted delta path + token/step/loss metadata → `submission`
- pools waiting for an online aggregation (`agg_queue`) → `scheduling`
- cross-check survivors/outliers → `verification`
- round close → `publication` (record also mirrored to
  `data/public_rounds.jsonl`)

On boot, `startup()` calls `_restore_orchestrator_state()`. A round is restored
only when its persisted state is `open` and the step saved with it is not ahead
of `global_step`; otherwise the server starts the next round as before. The
saved step is usually behind, because online mode advances `global_step` while
the round stays open. Restore rebuilds:

- `round_state` (number, start time, duration, last aggregation, participating
  clients)
- `pools` in state `forming`, `training` or `completing`, with their member
  lists and the steps their weights came from (`base_step`, `weight_step`),
  which the staleness damping needs. A pool that was completing (cross-check
  running, not yet queued) comes back as training with its deltas, and the
  first cleanup pass completes it again. A completing pool with no deltas left,
  or whose deltas are already in the aggregation queue, is dropped here.
  `_restore_agg_queue()` brings the queued ones back
- `client_pool_map` for the members that still owe a delta
- `active_clients` for every member, so the first cleanup pass counts their
  silence from the restart
- `db["tasks"]` from each pool's task metadata
- live `task_tickets` (unconsumed and unexpired)
- each pool's `deltas` mapping for submissions whose delta file still exists

The legacy sweeping of `checkpoints/pending_deltas` is skipped when a round was
restored, so the reconstructed delta paths remain valid.

Before the restore, `startup()` calls `_sync_step_to_weights()`. It compares
`checkpoints/weights_step.json` to `global_state.json`. The first is written
with every save of `*_latest.bin` and holds the step plus the size and mtime of
both weight files. When the weights are older, `global_step` goes back to their
step and the outer momentum files are deleted. Only when no updates were lost
does a restored round get back its applied tokens and weight from
`checkpoints/round_tokens.json` (`_restore_round_progress()`).

`_restore_agg_queue()` runs on every boot, whether or not the round was restored. Pools in
state `queued` go back to the aggregation queue and their deltas are kept. Pools in state
`applying` belong to a batch the restart cut short and are not applied again: the saved
weights may already hold part of it.

## P1.2 — signed tickets and idempotent finalize

Tickets are Ed25519-signed by a persistent node key
(`orchestrator_node_key.pem`, mode 0600, created on first boot). The signing
payload is canonical JSON with schema `ng-ticket-1` and binds:

`ticketId`, `clientKey`, `round`, `taskId`, `poolId`, `createdAt`,
`expiresAt`, `stepBudget`, `tokenBudget`, `nonce`, `baseWeights`.

`baseWeights` is `step:<global_step>` for the current round, so a ticket issued
before an aggregation is rejected with `base_weights_changed` instead of being
applied to a different model.

The signed object is included in the `/fl/task` metadata as `ticket`; the
client can ignore it today. The server validates expiry, task id, ticket id,
consumption, and base weights before accepting an upload. Rejections use
`HTTPException(403, detail={"reason": "<machine-readable>"})`.

Uploads now have durable rows from `/fl/submit/init`, per-chunk receipts, and a
stored finalize response. A retried `finalize` after the in-memory upload
context is gone returns the original body instead of `404`. Submission
registration uses `sha256(ticketId + upload checksum)` as the unique content
key, so a duplicate finalize cannot create a second delta.

## P1.3 — presigned data plane

`orchestrator/objects.py` implements the grant format. `LocalObjectStore` is
the development backend and the reference implementation for S3/R2:

- A grant is an HMAC-SHA256 token over `key \n expires_at \n sha256`, returned
  as `{key, url, method, headers, expiresAt, sha256}`.
- `PUT /fl/object/{key}` verifies the token and expiry, streams to a temp file,
  checks the SHA-256, and commits atomically. A bad or expired grant is `403`;
  a hash mismatch is `400 {"reason":"object_hash_mismatch"}`.
- `/fl/submit/init` returns the grant under `object`. The client can PUT the
  delta directly; the orchestrator only sees the grant and the finalize call.
- `finalize` accepts `{objectKey, sha256}` and re-hashes the stored object
  before processing. A retry still replays the stored response.
- `CONTROL_PLANE` counts requests and Content-Length bytes on `/fl/*` except
  `/fl/object`; it is exposed in `/fl/round_status`. Object PUT bytes are not
  in the control-plane count.
- HF weight metadata now carries each file's LFS SHA-256 (from the HF tree
  API). The client verifies a fresh download against it and deletes the file
  and raises on mismatch.

## P6.2 — held-out evaluation and nutrition label

`_publish_round_record()` now attaches an evaluation instead of `eval=None`:

- a configured loss-check result (`LOSS_CHECK_MODE` not `off`) becomes
  `{mode, loss, source: "loss_check"}`;
- otherwise `CROWDGPT_EVAL_URL` is called at `POST /eval` and its
  `{loss, ciLow, ciHigh, windows, manifestSha256, modelSha256}` is stored;
- with neither configured, `eval` stays `null` and `nutrition.json` says
  `{"status": "unevaluated"}`. A reported training loss never fills this field.

`data/nutrition.json` is written atomically at round close with the base
revision, global step, weight digests, verified vs reported tokens, contributor
count, trained parameters, evaluation, and explicit limitations. It is copied
into the Hugging Face upload folder next to `rounds.jsonl`.

`tools/eval_local.py` evaluates a hash-pinned manifest (`--mode uniform` for
the ln(vocab) reference, `--mode checkpoint` for a real flat checkpoint) and
`tools/eval_service.py` is the HTTP sidecar the orchestrator calls.

## P6.3 — verified ledger and proposals

`submissions.user_uuid` is filled best-effort from the auth session at finalize.
`LeaderboardService.verified()` aggregates only accepted submissions (verification
verdicts are joined in and a rejected outlier is excluded even for historical
rows), groups accounts by UUID and anonymous contributors under `anonymous` so no
IP is exposed, and counts duplicate content once because the content hash is
unique. `/api/leaderboard/verified` returns
`{source: "verified", entries, totals}`; `/api/leaderboard/reported` wraps the
legacy profile totals with `source: "reported"`. `/api/leaderboard` remains the
legacy array for existing clients.

`ProposalService` adds `proposals` and `votes` tables plus
`/api/proposals` (list/create) and `/api/proposals/{id}/vote`. Creating a
proposal requires an authenticated account and is rate-limited; vote weight is
the actor's verified token total (anonymous `ip:<addr>` keys normalize to their
ledger row), a zero-weight actor gets `403 verified_contributor_required`, and
voting again replaces the ballot rather than adding a second one. Public
proposal payloads hide anonymous addresses.

## P6.5 — opt-in 1-bit codec on the wire

The server no longer decodes this codec. The `ngd1` branch left `server.py` in
bf58f53, and only `orchestrator/compression.py` remains. Deltas are sparse
(`SPK2`/`SPK3`, see [SPARSE_DELTAS.md](SPARSE_DELTAS.md)).

`orchestrator/compression.py` implements the opt-in `NGD1`/`NGD2` delta codec.
A dense client with `CROWDGPT_DELTA_CODEC=ngd1` writes `4-byte metadata length +
metadata + NGD2 frames`; the `process_decompressed_payload` branch for
`deltaCodec == "ngd1"` decodes each frame into the dense bf16 stream, checks
finiteness and the total parameter count, and leaves the engram tail reader
unchanged. The default `bf16` path is untouched.

The codec is lossy: one sign bit plus one fp16 mean-absolute scale per
1024-value block. The client documentation reports a 31.6x ratio (0.126
bytes/param) on a synthetic 4M-value fixture, projecting ~83.2 MB for
657,787,392 base parameters (the model of the time, Crowd-v1.7 has 661,049,233); a captured production delta is still unmeasured.
Malformed, truncated, oversized, or trailing frame data is rejected with a
`400` reason.
