# Verified v1.7 BF16 checkpoint patches

This feature changes the coordinator-to-Hugging Face publication and the subsequent client download. The optimiser, SPK3 submissions, pool comparison and full local checkpoints are unchanged.

## Rollout

Starting with server 3.32, a v1.7 coordinator with HF publishing enabled selects `paired` automatically so updated Python clients (4.56+) can download smaller verified patches while unmodified WebGPU browser, Rust and older clients keep reading full weights. Check `hfPatchMode`, `minClientVersion` and `minWebClientVersion` in `/fl/round_status`. The browser trainer is held only to `minWebClientVersion` (`CROWDGPT_MIN_WEB_CLIENT_VERSION`, off by default), but periodic mode still refuses it at `/fl/task`. Other models and servers without HF publishing stay in `off` mode.

| Mode | HF publication | Compatibility |
| --- | --- | --- |
| `off` | Ordinary full weights, no patch work | No extra client requirement |
| `paired` (v1.7 with HF default) | Full weights plus patches when smaller | Browser, Rust and older clients read the full files. Updated Python clients (4.56+) with a matching cache can save bandwidth. **Increases publisher traffic** |
| `periodic` | At most three patch-only watchdog commits per full base | Requires client 4.56+ and metadata-only requests with `X-Client-Checkpoint-Diff: xor-zlib-v1` for all tasks. Other clients (including unmodified browser and Rust trainers) receive HTTP 426 even on a full step |

In periodic mode the coordinator never streams weights. A patch-capable client that asks for the stream (a task request without `skip_weights`, for example after a failed Hugging Face download) gets 503 with `Retry-After: 60`. While no Hugging Face revision fits its pool, `/fl/task` answers `{"status": "wait"}` with `X-Status: wait` and does not hand out the task.

Set `CROWDGPT_HF_PATCH_MODE=periodic` before startup only once every active trainer supports verified checkpoint diffs, or `off` to disable patch generation. A Python client can set `CROWDGPT_CHECKPOINT_DIFF=0` for full downloads in paired mode.

Periodic mode requires a version header even with `CROWDGPT_BLOCK_UNVERSIONED=0`. A higher `CROWDGPT_MIN_CLIENT_VERSION` or saved admin minimum still applies. Clearing the admin minimum leaves the automatic floor and any environment minimum in effect. The automatic floor is never written to disk.

A restart clears the in-memory anchor. The first subsequent upload is full. A full publication retains one local hard-linked copy of the exact BF16 bytes in `checkpoints/.hf-bf16-base` (allow another 2.02 GB on v1.7). The anchor is checked while encoding. Both files must have the same size as their respective bases, change content and save at least 10% each. A missing or damaged base, low space, unchanged role, failed compression or retry selects a full upload. Manual and round uploads and publications containing FP32 or EMA weights always include full files. Encoding runs outside the model update lock.

In periodic mode the public BF16 files and `training_state.json` stay at the last full anchor between full uploads. Intermediate state is published separately as `checkpoint_diff_state.json`. Treat a patch as a transfer optimisation. Keep local recovery checkpoints. Before disabling periodic mode, publish and verify a full checkpoint, let pinned patch tasks finish, then restart in paired or off mode. A restored pool with a patch-only pin still needs a compatible client. Ignore leftover patch files without a matching, current descriptor.

## Wire contract

The HF commit contains `checkpoint_diff.json` and both `model_bf16.xor.bin` and `engram_bf16.xor.bin`. The coordinator verifies the pinned HF LFS identities before advertising the descriptor as `weights.checkpointDiff`. Each pool pins one revision and target step. In patch-only mode the normal full URLs at that revision still contain older bytes, so task metadata omits those URLs.

- The descriptor contains `codec` (`xor-zlib-v1`), `baseRevision` (full commit), `baseStep`, `step`, `patchOnly` and `files` with `model` and `engram` entries. Each entry contains `size`, `baseSha256`, `targetSha256`, `patchSize` and `patchSha256`. An empty object indicates a regular full checkpoint.
- Split each complete safetensors file, including its header, into 262,144-byte blocks with a possibly shorter last block. Each frame consists of a little-endian uint32 compressed length followed by a zlib stream of the bytewise XOR of base and target. No chaining, tensor conversion or executable serialisation.
- Verify the pinned base, patch and complete target hashes, check the exact sizes and end of stream, then atomically install the target. In paired mode a failed patch falls back to the full file at the same revision. In periodic mode a cold client first fetches the exact full anchor. An invalid required patch fails the task rather than loading older weights. A cold client can download **more** bytes than with an ordinary full checkpoint.

## Isolated full-file measurements on SENECA

Each pair uses 1,322,098,554 model bytes and 699,999,320 Engram bytes, totalling 2,022,097,874. Patch sizes exclude the small JSON descriptors. All six reconstructed files matched the targets byte for byte and by their published SHA-256.

| Crowd-v1.7 steps | Patch bytes | Reduction with cached anchor | Encode | Rebuild |
| --- | ---: | ---: | ---: | ---: |
| 1720 to 1741 | 860,783,154 | 57.4% | 18.61 s | 21.47 s |
| 1741 to 1748 | 492,590,649 | 75.6% | 18.38 s | 16.45 s |
| 1720 to 1748 | 898,711,765 | 55.6% | 19.13 s | 20.08 s |

Revisions in [CrowdGPT/Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7/commits/main) were `58ab5e4d638baaa4e9384961c1a60ab375453e1b`, `62939226b14569089333dde220d7612a3b0a340d` and `87524bc789ac588b1237586a47b0f50c3844bcde` in step order. A local HTTP test of the Python downloader also loaded the 1748 result through safetensors with an empty cache (four requests), just the 1741 anchor (two patch requests) and the target already present (zero requests).

These timings measure CPU and disk work on one host. The byte counts compare payloads for three pairs. They do not measure actual Hub transfer after deduplication, the time saved on any specific connection, or training throughput. HF writes were simulated locally. Validate a separate test repository before enabling periodic mode in production.

---

## Historical v1.6 proposal

**Proposal for CrowdGPT-Server and its client · Crowd-v1.6 pilot**

**Decision requested.** Measure lossless patches between consecutive published Hugging Face checkpoints before changing the download protocol. Keep full checkpoints available. Offer a patch only when a returning client already has its exact base and the transfer is worthwhile.

This PR includes a [standalone experiment](../tools/study_checkpoint_diffs.py) and a proposed contract for the publisher and reader. It does not enable a new server route, publish an artifact, change client behavior or require a new dependency. The server repository is the starting point because only the publisher has both the canonical target bytes and a stable point at which to describe them.

## What could be saved

The [Crowd-v1.6 files](https://huggingface.co/Vxtzq/Crowd-v1.6/tree/main) used for BF16 training measured as follows on one cached revision. All sizes here are decimal bytes.

| Role | Full file | Observed size |
|---|---|---:|
| Base model | `model_bf16.safetensors` | 1,315,574,872 |
| Engram | `engram_bf16.safetensors` | 700,001,368 |
| Both | | 2,015,576,240 |

If both files have changed and **all required patches together** total 400,000,000 bytes, a returning client saves 1,615,576,240 bytes, about **80.2%** before metadata and retries. This is a target. No production checkpoint pair was measured for this PR. An unchanged file already costs zero weight bytes on a valid cache hit. A client with Engram disabled needs only the model. Compare against those actual costs, never a fixed 2 GB per task.

Publishing additional files can increase publisher bandwidth, storage and CPU time. A 400 MB patch plus the two complete files would mean about 2.416 GB of logical artifacts for those roles. Measure actual transfers separately, including any backend deduplication. Publication overhead is paid once per revision, while client savings depend on how many eligible contributors return with the right cached base.

### Why a raw weight difference is insufficient

The [SafeTensors file format](https://github.com/safetensors/safetensors#format) stores a header and tensor bytes. Giving a dense BF16 tensor the name `diff.safetensors` does not compress its elements. Subtracting and adding rounded floating-point values can also fail to reproduce the exact target. Approximation or dropping small coordinates would change the cohort's initial state.

Use a reversible transform over serialized bytes, including the header. For aligned files of equal length compute `patch_bytes = old_bytes XOR new_bytes`, then compress the result. The receiver decompresses and XORs with the same base. Unchanged bytes produce zeros. If many bits change, the result may compress poorly. The server must compare the actual package size to the full artifact. This is independent of SPK2, which encodes client training updates in the opposite direction. An upload's sparsity cannot predict the difference between aggregated checkpoints.

## Preserve the current fast paths

- [Publication](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L6273-L6364) serializes the model and Engram from one snapshot under `_apply_lock` and publishes a folder to Hugging Face. Optional FP32 and EMA artifacts are outside this pilot.
- [Revision tracking](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L6061-L6104) refreshes file sizes and hashes, and retains a ring of immutable revisions. [Task metadata](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L6140-L6186) selects an eligible revision for the task. The patch must resolve to that exact revision even if a newer one is available.
- [Client downloads](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/weights.py#L33-L115) already identify cached blobs per role, skip cache hits and verify new downloads when hashes are supplied. [Background prefetch](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/weights.py#L126-L150) can independently pull the latest weights. Both entry points must share the new selection logic, or prefetch could pay for the full file before a task requests its patch.

## Publisher design

1. **Choose the base.** Use the last successfully published and verified bytes for the same repository, architecture, role, layout and dtype. Keep at most one eligible prior base per role for the initial experiment. Skip when the local base has been evicted. Avoid downloading 2 GB solely to create a patch. Do not use a local training update, mutable model tensor, EMA snapshot or arbitrary step as the base.
2. **Snapshot normally.** Keep the existing snapshot lock and task metadata semantics. Hash and encode from immutable serialized files after releasing the training lock. Bound working memory and scratch space. Stop optional encoding on deadline or resource pressure. A failed experiment must leave the normal full-file publication available.
3. **Decide independently per role.** Skip identical bytes, incompatible shapes, different file lengths, missing digests and marginal savings. Keep the ordinary full file for every role. For each useful patch, prepare a separate artifact such as `model_bf16.diff.safetensors` or `engram_bf16.diff.safetensors`. This lets a client combine a cache hit, a patch and an ordinary download as needed.
4. **Publish consistently.** Put the accepted patches and a small versioned manifest alongside the two full files in the same immutable Hugging Face commit. Publish an explicit empty manifest when no patches qualify. Earlier optional files may remain in a repository tree, so presence by filename never authorizes reuse. An entry must bind to the current target. The final commit ID becomes known after upload. Resolve all relative paths against that ID instead of trying to embed a commit's own ID in its contents.
5. **Advertise only verified entries.** Extend the per-revision record and the existing BF16 metadata with optional descriptors. Verify each target digest and size against the corresponding full file and each patch's identity against the pinned published artifact. Keep the mandatory file list unchanged. Missing or inconsistent patch metadata disables that option alone. Preserve old revision entries for already assigned pools. Handle retries and restarts without advancing the base on failed publications.

### Suggested per-role contract

| Value | Meaning and validation |
|---|---|
| Manifest version, codec and role | Recognized schema, exact transform and framing, either `model` or `engram`. Unknown combinations use existing downloads. |
| Base identity | Prior immutable revision for provenance, byte length and SHA-256 of the complete source file. An identical cached blob under a different commit is eligible. |
| Target identity | Full target size and SHA-256 from the task's pinned full-file metadata, with matching repository, tensor layout, dtype and element count. |
| Patch identity | Fixed relative filename, packed size and SHA-256 for the whole patch file. No arbitrary URLs, filesystem paths or instructions from the payload. |
| Resource bounds | Supported block size, maximum frame length, exact decoded length and a single hop. Reject inconsistencies before allocation. |

The complete-file digest must be independent of the downloaded patch. Require a trustworthy full-target digest for this fast path, including for prefetch. If the coordinator or pinned Hugging Face listing cannot supply it, retain the current full download. Hashes protect byte identity within the existing trust model. They do not authenticate an untrusted publisher.

## Client reconstruction and fallback

Use one resolver from both task fetch and prefetch. Resolve prefetch to an immutable commit before checking the manifest. Do not let a prefetch move an assigned task to a different revision.

```text
for each required role in the pinned revision
    if the target is cached and valid, reuse it
    else if a supported patch is smaller and the verified base is local
        fetch and verify the patch, reconstruct into a temporary file
        if full target size, digest and tensor checks pass, install it
        otherwise discard the temporary output and fetch the full target
    else fetch the full target
```

- Use the current [allowed-origin checks](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/weights.py#L50-L63), [cross-process download lock and resume logic](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/download.py#L91-L139). Coordinate concurrent prefetch and task requests by final target identity. Recheck the cache after taking the lock. Avoid reacquiring a non-reentrant target lock on fallback. Keep partial files for different roles, revisions and encodings separate.
- Verify the base before use. Pin it against [cache pruning](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/hf_cache.py#L28-L59) during reconstruction. Check free disk for the temporary patch and full new target. Preserve the existing good file until its replacement is verified. Never patch a memory-mapped training file in place.
- Validate the external patch length and digest before decoding. Use a bounded SafeTensors reader, check the schema and reject unknown codecs, oversized headers, malformed offsets, excess output, trailing data and incomplete frames. Stream to a same-volume temporary file while hashing. Check full-file digest, length and expected tensor properties before atomic promotion into the ordinary content-addressed cache.
- On a wrong base, missed revision, expired URL, insufficient space, broken patch or digest mismatch, abandon the patch path for that target and use the existing complete-file path once. Preserve user cancellation and existing retry limits. Do not fall back to another model revision or recursively walk a chain. On an explicit stop, clean up and stop.
- Release both roles to training only when they correspond to the same pinned assignment. Keep ordinary coordinator streaming available through the existing fallback. No training precision change, additional GPU allocation or change to cross-check and credit rules is needed.

## Reproducible experiment

Run from the server checkout using Python 3.11+.

```sh
python -I -B tools/study_checkpoint_diffs.py
```

The example generates small deterministic byte patterns. It encodes a single U8 tensor called `xor_frames`. Each frame consists of an unsigned 32-bit little-endian compressed length followed by one zlib stream over up to 256 KiB of XOR bytes. The last block is shorter when necessary. The measured size includes the SafeTensors header, metadata and frame prefixes. The independently pinned manifest, request overhead and retries are excluded. The demonstration uses standard-library zlib at level 3 as a baseline. Compare Zstandard and a sparse byte-run representation separately before adopting a codec.

| Synthetic input | Full bytes | Patch bytes | Lowest weight transfer |
|---|---:|---:|---|
| Identical bytes | 524,368 | 2,702 | Cached, zero bytes |
| One low bit changed in 1/16 of BF16 words | 524,368 | 30,537 | Patch |
| Unrelated byte patterns | 524,368 | 524,874 | Full file |
| Length change | Different | Skipped | Full file |

Observed on Python 3.11.15 and zlib 1.3.1. Compressed sizes can vary by implementation. The 1/16 case is an artificial pattern, unrelated to actual update density. These fixtures only demonstrate reversible reconstruction and the need for a size check. They do not estimate a real model's compression ratio.

The tool compares locally generated headers and frames. It never accepts a network patch or installs weights. It checks a byte-for-byte round trip and rejects wrong bases, wrong roles, truncation, corruption, oversized frames and an incorrect target digest. An optional run reads two trusted, already downloaded files and requires temporary disk space for one patch at a time.

```sh
python -I -B tools/study_checkpoint_diffs.py --role model --pair old/model_bf16.safetensors new/model_bf16.safetensors
python -I -B tools/study_checkpoint_diffs.py --role engram --pair old/engram_bf16.safetensors new/engram_bf16.safetensors
```

The script compares file lengths and bytes. The caller must supply checkpoints with corresponding roles, model versions and layouts. It reports sizes and verifies output in a stream. It writes no persistent reconstructed weights.

## How to decide whether to ship

1. **Measure without publishing.** Start with at least 20 consecutive successful BF16 publications over different activity levels. Log per-role full bytes, patch bytes, build and decode time, peak RAM, temporary disk and verification outcome. Record revision gaps and explicit skip reasons. Repeat for slower CPUs and constrained disks. Include high-change and unchanged revisions.
2. **Model real cache states.** Report the distribution of bytes for both files changed, one changed, cold start, missing prior base, skipped revisions and Engram disabled. Compare with the current content cache on the same workload. Include patch failures followed by full downloads. Count prefetch traffic, failed transfers and publication costs. Measure time until the verified weights are ready, since less network traffic can still take longer on a slow CPU.
3. **Review the target.** Report the median and p95 combined bytes for consecutive eligible two-file updates and separately for all returns. Include the fraction at or below 400 MB. Report total savings as `1 − sum(actual transferred bytes) / sum(baseline transferred bytes)` across the same requests, retaining zero-byte cache hits. If the baseline total is zero, report zero bytes saved and leave the percentage undefined.
4. **Stage the reader.** Exercise legacy clients, missing target hashes, offline base eviction, a corrupt or stale manifest, wrong dtype, incompatible layout, cancellation, disk full, restart, simultaneous prefetch and fetch, and two pools pinned to different revisions. Verify identical complete files and successful loading for both roles. Force failure at each stage and confirm normal downloads still work.
5. **Roll out independently.** After evidence supports it, add optional publisher metadata, then an opt-in client path shared by foreground and prefetch. Require exact reconstruction in every accepted case. Start with a conservative minimum saving such as 10% after overhead. Pause on higher failure rates, slowed publication, worse time to training or any accepted mismatch. Return to full downloads by disabling patch selection and omitting new descriptors. Keep full files reachable for old clients and pinned tasks throughout.

**Maintainer choice.** Is saving returning clients' transfer time worth the additional publisher work and disk usage? The proposed first step is to collect real paired measurements with no live client behavior change.
