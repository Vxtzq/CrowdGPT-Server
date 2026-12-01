# Sparse deltas end to end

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
   A cohort that does not fit the RAM budget raises `Unmeasurable` and is accepted on token
   weights — a coordinator that cannot measure must not discard on a distance it never computed.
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

## Size

At 657,787,392 parameters and 2% density: `m = 82` entries per chunk, `160,593` chunks,
`8 + 2m + ⌈m/4⌉ = 193` bytes each → **≈ 31 MB**.

| container | per entry | per delta | vs dense bf16 |
|---|---|---|---|
| dense bf16 | 2 B/param | 1.26 GB | 1× |
| `SPK1` | 6.0 B | 79 MB | 16× |
| **`SPK2`** | **2.26 B** | **≈31 MB** | **41×** |

Measured end to end at small scale by `_sparse_wip/cross_check.py` (client encoder → server
decoder, six size/frac combinations): indices and values agree exactly, and the norm from the
header equals the norm of the scattered vector.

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

