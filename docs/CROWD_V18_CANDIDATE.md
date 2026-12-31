# Crowd-v1.8 Candidate #1 (Server Config, Layout & Online MLA)

This companion document summarizes the server-side additions for **`Crowd-v1.8` Candidate #1** (`modelVersion: "v1.8"`, `architecture: "CrowdV18"`). For the full architectural rationale, per-mechanism ablations, and `n=1,000` benchmark evidence, see `docs/CROWD_V18_CANDIDATE.md` in `Vxtzq/CrowdGPT`.

## Zero Impact on Canonical `Crowd-v1.7`

- `CROWDGPT_MODEL_VERSION` still defaults to `"v1.7"`.
- `CROWDGPT_OUTER_MLA_ALPHA` defaults to `0.0` (completely disabled, zero extra disk/RAM) on `v1.6` and `v1.7`, and `0.9` on `v1.8`.
- `CROWDGPT_WEIGHT_EMA_POWER_GAMMA` stays `64.0` on `v1.7` and defaults to `16.97` on `v1.8`.
- `USE_SPK3` stays strictly gated to `v1.7`'s pinned `661,049,233`-parameter layout; `v1.8` uses standard `SPK2` sparse deltas cleanly.

## Server Additions

1. **`MODEL_PRESETS["v1.8"]` & `_v18_param_layout(cfg)` (`src/crowdgpt_server/server.py`):**
   - Exact `657,959,004`-parameter dense core layout (`-3.09M` vs. `v1.7`'s `661,049,233`) + `349,999,616`-parameter sparse Engram table (`1.008B` total).
   - Bit-exact 1:1 parameter offset and initialization parity with `CrowdV18.core_named_parameters()`:
     - 128-aligned core-weighted 2-matrix `ReLU^2` FFN (`entry=[6528,6528,4864x4]`, `core=8x8192`, `exit=[4864x4,6528,6528]`).
     - Complementary half-zero `N(0, hd^-0.5)` initialization on GDN low-rank `s0_a` / `s0_b` so `S_0 = s0_a^T @ s0_b == 0` identically at step 0 using pure contiguous `const` / `scaled` slices (compatible with both `build_init_weights` and Canary Server Mode's 16 MiB `stream_init_weights_to_file`).
     - Exact step-0 identity initialization for `mudd_boundaries` (`w2 = 0, a = 0`), causal short-conv (`conv_w[0] = 1.0, conv_w[1:4] = 0.0`), chunk momentum (`mom_p = 0.0`), Householder `beta_scale = 1.90` bias (`-2.3332`), headwise attention gate bias (`+2.0`), and Context-Gated Engram (`k_proj ~ N(0, 512^-0.5)`, `v_proj ~ N(0, 0.01)`, `gate_bias = -2.0`).

2. **Trunk-Only Momentum Lookahead (`MLA`) (`src/crowdgpt_server/outer_step.py`, `server.py`):**
   - Applies `d_eff = d + alpha * (d - d_prev)` (`alpha = 0.9` on `v1.8`) to normalized trunk deltas `[wte_end:]` inside `_apply_base_deltas_banded` before outer Nesterov (`server_lr = 0.7, outer_momentum = 0.5`).
   - Strictly excludes leading `wte` (`[:wte_end]`) when `wte_outer_momentum == 0.0`.
   - Backed by a disk memmap (`checkpoints/outer_mla_prev.f32`) written to a staging file and promoted atomically (`os.replace` + `"populated": true` metadata) only after the `0.70–1.50` norm sanity check passes, with full cleanup on revert, rollback, reload, EMA promotion, HF restore, or reset, and page-cache eviction alongside `outer_momentum.f32`.
   - Normalizes by active opened-reader pool weight so online pool coalescing never distorts `d - d_prev` and reader failures never trigger phantom negative steps.

3. **Offline Nyström Bigram-PPMI SVD Initializer (`tools/svd_init_v18.py`):**
   - Two-pass streaming builder (~2 GiB peak RAM at `V=65536, M=4096`) that constructs the frequency-ranked Nyström Bigram-PPMI `[65536, 1536]` embedding matrix from training shard prefix (`uint16`), matched to `std = 0.02`, and atomically (`fsync` + `os.replace`) patches the leading embedding slice of `model_latest.bin` before step 0 (`-0.0274` nats at `0` runtime cost).

```bash
python tools/svd_init_v18.py \
  --shards /data/shards/chunk_0000*.bin \
  --max-tokens 50000000 \
  --patch-bin /data/runs/canary/tracks/v1.8-cand1/checkpoints/model_latest.bin
```

## Canary Server Mode Integration (Stacked on PR #195)

- `_CanaryHost.is_v17_like_config` delegates to `_is_v17_family_config` so `v1.8` canary tracks initialize Engram with `std = 0.01`, inherit `uint16` dataset defaults, and use streaming 16 MiB disk init with exact `S_0 == 0` step-0 parity.
- `_is_v18_config(cfg)` and `_is_v17_config(cfg)` treat a non-empty `architecture` field (`"CrowdV18"` vs. `"CrowdV17"`) as authoritative, so a Canary track running `CrowdV17` under a `v1.8-*` label is never misclassified as `CrowdV18`.
- `CanaryTrack` and `CanonicalOverride` carry `outer_mla_alpha` (JSON API key `outerMlaAlpha`, default `0.9` for `CrowdV18` / `v1.8`, `0.0` for `v1.6`/`v1.7`), wired into disk-streamed `canary_runtime.apply_deltas_disk_banded` (`checkpoints/outer_mla_prev.f32` with atomic `.tmp` staging, `"populated": true` metadata, and 128 MiB page-cache eviction) and preserved seamlessly across live promotion to canonical (`_rebind_canonical_state_paths` + `_apply_canonical_override_hyperparams`, overriding stale env defaults).
