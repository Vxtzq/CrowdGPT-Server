# Sparse deltas end to end

## Optional v1.7 control updates (SPK3)

Use the paired client and server on a test coordinator first. Set
`CROWDGPT_MODEL_VERSION=v1.7` and `CROWDGPT_V17_SPK3=1` on the coordinator
and keep the stock 1/16 sparse fraction. On clients use the default SK2 writer
and leave `CROWDGPT_DELTA_CODEC` unset. Deploy clients first. Drain outstanding
tasks before enabling or disabling SPK3, since in-flight submissions must
match the active format. v1.6 ignores the flag.

The client advertises `X-Client-SPK3: v17-fp32-1`. The coordinator requires
this capability before assigning work and selects it in `crossCheck.controlCodec`.
The client echoes the tag as `controlCodec` in the upload. A coordinator
with SPK3 disabled never requests this format.

Each protected block contains the magic `SPK3`, an FP32 scale initially set
to one, 124 pairs of uint32 offsets and lengths, 151,441 FP32 deltas and an
ordinary SPK2 block for the other 660,897,792 coordinates. All fields are
little-endian. The server verifies the layout against the pinned model and
restores original indices for cross-checks and aggregation. Only the server
can apply clipping through the scale. The separate Engram table is unchanged.
The base block grows from 94,251,185 to 94,836,356 bytes before compression.

## Original sparse protocol

The sizes in this part and the SPK2 part are for the model of the time, 657,787,392
parameters. Crowd-v1.7 has 661,049,233.

A dense bf16 delta for this model is `657,787,392 × 2 = 1.26 GB`, and the coordinator used to
write it **twice** per submission: once as a dense temp expansion of the incoming `SPK1` block,
then again as the stored delta. At 100 clients that is **367 GB of in-flight disk per round**
against a 150 GB budget, so the deployment could not run — not "ran slowly", could not run.

This is the change that makes it fit. Measured on this machine by
`tools/sparse_budget.py` (real upload → store → aggregate path, small model, real arithmetic
for the production numbers):

| | before | after |
|---|---|---|
| bytes on disk per delta (2% of coords) | 2.5 GB | **87 MB** |
| 100 clients in flight | 367 GB | **8.5 GB** |
| headroom in 150 GB | −217 GB | **+141 GB** |
| heartbeat latency while 24 uploads are in flight | 1442 ms | **4.8 ms** |
| weight update vs the dense path | — | **bit-identical** (`max|Δ| = 0.0`) |

## The wire format is unchanged

`SPK1` already existed on the client (`crowd_sparse.py`) and was already understood by
`krum_stream.py`. Nothing about the bytes on the wire changed; only what the coordinator does
with them.

```
<u32 meta_len><meta json><SPK1 block><u32 eng_count><u32 idx…><bf16 rows…>
                              ^^^^^^^^^^  12 B header: magic, entry count, flat length
                                          then count × (uint32 index + bf16 value)
```

`meta.baseBytes` declares the block length, which is why the engram tail is found after the
entries rather than after `model_size × 2`. A dense delta leaves the field unset and keeps the
old arithmetic exactly.

## What the coordinator does now

1. **Stores the block verbatim** (`process_decompressed_payload`). One write, no temp
   expansion, no second copy. `delta_norm` comes from the entry list, not from a dense scan.
2. **Canonicalises once, on write** — sort by index, sum repeats. Ascending is what the
   cross-check's `searchsorted` needs, and summing repeats means the stored vector equals what
   `index_add_` will apply. Without that, a peer could ship one coordinate *k* times and pass a
   norm cap computed from the entry list while writing *k*× the value.
3. **Never merges a sparse pool.** `_merge_pool_deltas_locked` reads deltas densely, so merging
   four sparse peers would need ~10 GB of RAM to produce a file larger than its inputs. The
   pool's deltas are applied separately with their token weights, which is the same weighted
   mean: `eff = pool_w × weight` over weights that already sum to 1.
4. **Recomputes the norm exactly** (`_compute_norm_server`), segment-summing repeats. The old
   version always read `model_size × 2` bytes, which for a sparse block walks into the engram
   tail or hits EOF and returns `0.0` — i.e. it rejected every sparse delta at aggregation.
5. **Cross-checks sparsely, exactly.** `‖a−b‖² = ‖a‖² + ‖b‖² − 2⟨a,b⟩` with the inner product
   taken over the union of two ascending index arrays. Mathematically identical to the dense
   computation, so the geometric gate keeps its meaning and its thresholds need no retuning.
   A cohort that does not fit the RAM budget is compared one band of parameters at a time, with
   the same result. If the comparison itself fails, nothing from that pool is merged.
6. **Asks for the right memory.** The aggregation guard used to demand 1.5 GB unconditionally
   and *silently skip the update* when it could not get it ("Round advances WITHOUT model
   update"). A sparse batch needs a buffer for one 8 MB block, so it asks for 0.4 GB.

## Thread lanes

One pool for everything is why a 100-client deployment locks up with an idle CPU: a volunteer
parsing a delta holds a worker for minutes, and a heartbeat queues behind it.

| lane | what | size |
|---|---|---|
| control plane | `/fl/task`, `/fl/heartbeat`, `/fl/round_status`, `/api/*` | anyio pool, `CROWDGPT_REQUEST_THREADS` (24) |
| upload | decompress → parse → store a delta (`_run_upload`) | `ThreadPoolExecutor`, `MAX_CONCURRENT_UPLOADS` |
| bulk | weight-stream chunk encoding (`_run_bulk`) | `ThreadPoolExecutor`, 8 |

Two more, both on the submit path with 100 peers:

* the weight stream is an **async** generator yielding 8 MB chunks through the bulk lane — a
  sync generator is driven by `iterate_in_threadpool`, which pins one request thread for the
  whole 1.3 GB response;
* `update_and_save_status` (which rewrites `users.json`, `leaderboard.json` and the public log)
  no longer runs per submission under a global lock. A submission marks the state dirty and one
  thread writes at most every 2 s, so submission latency stops scaling with `users.json`.

## Rolling it out

**Order matters: server first, then clients, or clients are refused.**

`CLIENT_CODEC = "sparse"` (module constant in `server.py`) makes the coordinator require sparse:

* `/fl/task` returns **426 `sparse_delta_required`** to a client that does not send
  `X-Client-Delta-Codec: sparse` — refused *before* it trains for half an hour and uploads a
  gigabyte that would be thrown away;
* `/fl/submit` returns the same 426 if a dense delta reaches it anyway (a script, or a client
  that ignored the task payload). Nothing dense ever enters a pool.

The updated `client.py` sends the header unconditionally and takes the codec from the task
payload (`crossCheck.targetDeltaCodec`, `targetSparseFrac`), so a fleet converges without
`CROWDGPT_DELTA_CODEC` being set on every machine. A local `CROWDGPT_DELTA_CODEC` still wins —
the person running a box with a poor uplink is the one who knows.

**Rollback:** set `CLIENT_CODEC = "off"`. Dense is accepted again immediately and no client
change is needed; the sparse path stays in place for whoever still sends it.

`/fl/round_status` reports `requiredDeltaCodec` and `sparseFrac`, so the current expectation is
visible without the shell.

## What is measured, and what is not

Measured here: the real upload/store/aggregate path against the dense equivalent (bit-identical
weights), the disk arithmetic at 657.8 M parameters, and heartbeat latency under 24 concurrent
uploads.

Not measured here: 100 real GPUs, real upload bandwidth, and the aggregation wall-clock at full
model size. Those need the deployment. `tools/sparse_budget.py` prints the numbers it can prove
and fails loudly on any of them.

---

# SPK2 — the SparseLoCo 2-bit container (arXiv 2508.15706)

`SPK1` was global top-k with bf16 values: 6 bytes per entry. That is still 79 MB per delta at
2%. `SPK2` is the configuration the paper actually measures, and it is 2.26–2.65 B per entry.

## What the paper does, and what this implements

Read from the paper (§4, Algorithm 1, Table 1), not from a summary:

| paper | here |
|---|---|
| TOP-k **per chunk**, chunk 4096 (64×64 grids for 2D params?) — "avoiding inefficient global TOP-k over entire parameters" | top-k per 4096 consecutive positions of the flat vector (the coordinator has no 2D shapes) |
| 2-bit quantization of the selected values, "all selected values from the same tensor together" | per **chunk** instead of per tensor — same idea, tighter distribution, and it keeps the block self-describing so the server needs no layout knowledge |
| Intellect-1 statistical scheme: centre by the mean, `[−6σ, 6σ]` into 4 uniform bins, transmit the **centroid** of each bin | identical, 4 × fp16 per chunk |
| error feedback `e ← e + Δ − Δ̂`, i.e. subtract the **dequantized** value | identical — this is the part the old client got wrong (it subtracted the pre-quantization selection) |
| β = 0.95 residual decay, EF frozen for the first 5% of outer steps | **not implemented.** EF is pure accumulation (β = 1), which is the unbiased choice, and there is no known horizon to take 5% of in an open-ended run. Both are knobs to add if early training shows instability. |

## Wire format

```
<u32 meta_len><meta json><SPK2 block><u32 eng_count>…
SPK2 = "SPK2" | u32 chunk, n_chunks, total, m_full, m_last
       then per chunk, in order: m × u16 offset  |  ceil(m/4) B of 2-bit codes  |  4 × fp16 centroid
```

The magic selects the decoder, so `baseCodec` stays `"sparse"` and a client upgrade and a
coordinator upgrade can land in either order. `SPK1` blocks still decode — the reader
dispatches on the magic.

## Density: 1/32, which is the point the paper actually measures

The default has since moved to 1/16 (`CLIENT_SPARSE_FRAC = 0.0625`, `CROWDGPT_SPARSE_FRAC`
overrides it). What follows is the reasoning for 1/32 as it was written.

`CLIENT_SPARSE_FRAC = 0.03125` — 1/32, announced to every client in `targetSparseFrac`.

Table 1 (512M, R=8, H=15, 10B tokens) sweeps dyadic densities and the result is **not
monotone**:

| density | loss | vs dense DiLoCo (2.76) |
|---|---|---|
| 0.78 % (1/128) | 2.79 | **worse** |
| **3.12 % (1/32)** | **2.70** | **better** |
| dense DiLoCo | 2.76 | — |

The repository had been shipping `0.02`, which the paper never evaluates — it sits between a
density that loses to dense and one that beats it. Shipping the documented operating point
instead costs bytes: `m = 128` entries per chunk rather than 82, so ~45 MB per delta rather
than ~31. That is the trade, and it is worth stating plainly rather than shipping an untested
middle.

## Size

At 657,787,392 parameters and 1/32 density: `m = 128` entries per chunk, `160,593` chunks,
`8 + 2m + ⌈m/4⌉ = 297` bytes each → **≈ 45.5 MB**, measured with the real encoder and decoder.

| container | per entry | per delta | vs dense bf16 |
|---|---|---|---|
| dense bf16 | 2 B/param | 1255 MB | 1× |
| `SPK1` | 6.0 B | 79 MB | 16× |
| **`SPK2` at 1/32** | **2.32 B** | **45.5 MB** | **28×** |

Per volunteer that is ~182 MB per round at 4 deltas (against 5 GB dense), and ~8.9 GB for the
fleet at 200 deltas.

Verified end to end: the client's encoder and the coordinator's decoder agree exactly on
indices and values at this density (`tests/test_sparse_delta.py` pins the byte layout, and a
cross-repo run of both halves confirms `m = 128`, 297 B/chunk).

## What it buys, per the paper

512M model, R=8, H=15 inner steps, 10B tokens:

| method | density | loss | pseudo-grad | quantization |
|---|---|---|---|---|
| AdamW DDP | 100% | 2.69 | 1.02 GB | 16-bit |
| DiLoCo | 100% | 2.76 | 512.40 MB | 8-bit |
| DeMo | 3.12% | 2.86 | 40.03 MB | 8-bit |
| **SparseLoCo** | **3.12%** | **2.70** | **17.21 MB** | **2-bit** |
| SparseLoCo | 0.78% | 2.79 | 5.45 MB | 2-bit |

So at 3.12% the sparse 2-bit update **beats dense DiLoCo** while sending 30× less, and "2-bit
quantization can be achieved at almost no performance cost" (Table 7, Figure 3). That is the
answer to "what does this cost on convergence" — for this delta shape, measured, nothing.

## Rollback

Per client: `CROWDGPT_SPARSE_CONTAINER=sk1` (bf16 values, 6 B/entry). Fleet-wide:
`CLIENT_CODEC = "off"` on the coordinator, which goes back to accepting dense.

## Still not measured here

The loss effect on *this* model. The paper's numbers are on LLaMA-style 178M–2B trained with
AdamW at H=15; Crowd-v1.5 is 657.8M at H≈11 with engrams. The 2-bit error is measured at the
tensor level (a third of the spread on a Gaussian chunk), not at the loss level.

---

# Open work — handoff

Status at server 3.50: items 1 and 2 are done, item 3 is still open, and the red tests
are fixed. The release steps of item 1 are removed, the rest is kept for the reasoning.

Three things are **not** done. Each is written here with the measurement that makes it worth
doing, the exact place to change it, and how to tell whether it worked, so it can be picked up
without re-deriving any of it.

## 1. Release the 4.7 client (blocking, and it has an order)

Done. The server reads SPK2 (`krum_stream._parse_spk2`) and SK2 is the client's default
writer. The release steps that were here (`sign.py`, the `feat/sk2-2bit` branch) no longer
exist.

## 2. Move the weight download off the coordinator (~402 GB → ~100 GB per round)

Done, in a slightly different form. `_build_hf_weights_metadata` now hands out the newest
published HF revision that is at most `CROWDGPT_HF_STALE_STEPS` (128) steps behind instead of
requiring equality. Checkpoint patches ([CHECKPOINT_DELTAS.md](CHECKPOINT_DELTAS.md)) cut the
download further. The analysis below is from before.

`server.py:3285`:

```python
if hf_revision_global_step != global_step: return None
```

In `online` mode `global_step` advances once per completed pool — roughly every 54 s at 200
deltas per 3 h round — while HF is published once per round. The equality therefore almost
never holds, so `hfDirectDownloads` is effectively always false and **every task streams
`global_weights` + `global_engram_weights` from the VPS**: 1.32 + 0.70 GB ≈ 2.02 GB per task,
× 200 tasks ≈ **402 GB outbound per round**, against 6.2 GB of delta upload. The download is
65× the upload, and no delta codec touches it.

The client already caches weight blobs keyed by revision (`_weight_cache_path`), so pinning
the base to the last published revision lets the ~4 tasks a client runs in a round share one
download, and later rounds reuse the cache.

The change is a staleness window instead of equality:

```python
if global_step - hf_revision_global_step > CROWDGPT_MAX_STALE_STEPS: return None
```

**The cost is a training decision, not a detail:** the client would then train from a base up
to one HF publication old (~200 online updates, ≈5 % of ‖W‖ in norm). Ticket staleness already
permits 64 steps; this permits a round. Verify with `hfDirectDownloads` in `/fl/round_status`
and by watching server egress.

## 3. Quantise the engram rows instead of dropping them (~67 MB → 8–17 MB)

Still open. `krum_stream.read_engram_tail` reads bf16 rows.

The engram tail is the **dominant** part of a submission: 227,865 rows × 1536 × 2 B is a
668 MB table, and the 10 % row cap is up to 67 MB per delta against a 31 MB SPK2 base block.

Lowering the cap is the wrong fix, and that was measured rather than argued. The selection is
already mass-based (`_select_rows_by_mass`: smallest prefix covering 99.5 % of the update mass,
capped at `CROWDGPT_ENGRAM_DELTA_MAX_FRAC = 0.10`). On a power-law row-mass distribution — what
an engram looks like — 2 % of the rows covers **81.8 %** of the mass and 1 % covers **77.8 %**.
The cumulative mass of a power law never ends, so any cap below what 0.5 % omission needs
silently discards real update mass while still reporting success. Keep 0.10; the client now
logs rows/bytes/coverage on every submission so the real distribution can be read from
production instead of guessed.

The lever that does not cost mass is **bytes per row**. A row is 3072 B of bf16 and the
coordinator applies it as `avg * lr * trust * pw_total` with `pw_total ≈ 0.005`, i.e. attenuated
~150× before it is written — so the tail tolerates coarse values exactly as the base delta now
does. 4-bit per row → ~17 MB, 2-bit → ~8.5 MB, at identical row selection.

Where: client `_engram_sparse_delta` (encode), server `krum_stream.read_engram_tail` (decode),
and the accumulator in `server.py::apply_round_aggregation` — which already consumes
`(indices, values)` and scales by `eff`, so it needs no arithmetic change. A per-row fp16 scale
plus 2-bit values, same pattern as `SPK2`, keeps the wire self-describing. Verify: the logged
mass coverage must be identical to the bf16 path while the tail bytes fall 4–8×.

## Pre-existing red tests (not caused by any of the above)

Fixed. `tests/test_aggregation_v2.py` now sets `CROWDGPT_AGG_MODE="round"` for the cases that
need it, and CI runs the whole suite on every push.

`tests/test_aggregation_v2.py` encodes the arithmetic of `CROWDGPT_AGG_MODE = "round"` while the
repository ships `"online"`, so ~18 of its cases fail on `main` before any of this work; and
`_round_ref_steps(500)` returns 63 (with `TARGET_ACCUM_STEPS = 8`) where the test expects 16.
Anyone touching the aggregation should fix the tests or the defaults — their failure is not
evidence that a change broke something.


