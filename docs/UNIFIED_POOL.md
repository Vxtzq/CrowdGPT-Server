# Unified Crowd-v1.7 Pool: Design & Empirical Verification

This document summarizes the design of unified Crowd-v1.7 pool matchmaking (`CROWDGPT_UNIFIED_POOL`, default enabled on `v1.7` in Server 3.40, building on PR #178, with `CROWDGPT_UNIFIED_ENGINES=crowdgpt-v2`) and combines the empirical SPK3 cross-check measurements collected across:

1. **Controlled 4-GPU cross-generation NVIDIA + cross-vendor AMD CDNA4 ROCm replays** (`600` and `896` microsteps, 49 pairs).
2. **Controlled 5-way precision × kernel × optimizer replays on RTX 4090** (`bf16` vs strict IEEE `fp32`, `fla` vs `torch`, `AdamW8bit` vs `AdamW32`, `600` and `896` microsteps, 20 pairs).
3. **Independent SENECA community & lab benchmarks** ([seneca-lm.net](https://seneca-lm.net/?study=community&metric=tok_s#results), 2026-12-25: 9 GPUs across NVIDIA Ampere/Ada/Blackwell and AMD RDNA4, Linux & Windows, compiled & eager, serial & full-batch, cross-checked against an AMD Radeon AI PRO R9700).
4. **Apple Silicon MPS (`M1 Max`) replay** against the exact same pinned checkpoint and chunk as Studies 1–2.
5. **Cross-engine Rust `crowdgpt-v2` (Vulkan F16 `GpuAdamW` / `HostAdamW`) ↔ PyTorch ROCm (`BF16 FLA` / `BF16 Torch` / `FP32 Torch` / `AdamW8bit`)** live 1.01B Crowd-v1.7 replays (`T=4096`, `embproj1`, `SPK3`, real `CrowdGPT-v2-600B` tokens, 12+ pairs).

Across all **95+ completed cross-check pairs** above (49 cross-gen/CDNA4 + 20 precision/kernel/optimizer + 9 SENECA community + 5 Apple Silicon MPS ↔ CUDA + 12+ Rust `crowdgpt-v2` ↔ PyTorch), **100% pass** the server's `n=2` acceptance gate (`SPK3 cos >= 0.50`, `norm_ratio <= 4.0`), with the lowest measured SPK3 cosine at **`0.8478`** (`>= 0.9317` for `crowdgpt-v2`) and worst norm ratio at **`1.0121`** — well over `+0.34` cosine margin above the rejection floor.

---

## 1. Motivation: Live Production Pool Fragmentation

Prior to unified pooling, CrowdGPT-Server segmented volunteers into strict silos by backend (`CUDA`, `ROCM`, `MPS`, `XPU`, `CPU`), GPU compute capability / architecture (`POOL_BF16="arch"`), precision (`bf16` vs `fp32`), DeltaNet kernel (`fla` vs `torch`), compilation state (`compiled` vs eager), and optimizer (`adamw8bit` vs `adamw_fp32`). Whenever fallback paired peers across those boundaries, the server forced every member down to the lowest common denominator (`fp32`, `torch`, `adamw_fp32`).

An audit of live production pool logs (`public_log.json` and `/api/stats`, 204 pools over 6.6 hours) showed the throughput cost of those silos:

- **31.0% (`35 / 113`) of BF16 + BF16 pairs** were forced down to FP32 solely due to cross-generation compute-capability differences, dropping average pool throughput by **3.8×** (`922 tok/s` vs `3,486 tok/s`, avg `276` vs `744` microsteps).
- **33 additional mixed pools** pulled a BF16-capable peer down to FP32 alongside a slower FP32 peer (`272 tok/s` avg).
- **ROCm and Apple Silicon starvation:** `/api/stats` repeatedly showed lone `ROCM-bf16-rocm` clients stuck in `"forming": 1, "training": 0` because strict backend equality prevented pairing with CUDA peers.
- **FLA → Torch penalty:** Forcing a fused `fla-core` peer down to pure-PyTorch DeltaNet slows training by **1.5× on RTX 4090** (`9,609 → 6,599 tok/s`) and **3.0× on AMD MI350X** (`45,403 → 15,291 tok/s`).

---

## 2. Unified Pool Policy & Client Compatibility

### What changes vs. what stays strictly enforced

| Dimension | Legacy `v2.3` (`CROWDGPT_UNIFIED_POOL=0`) | Unified `v1.7` (`CROWDGPT_UNIFIED_POOL=1`, default) |
|---|---|---|
| Desktop PyTorch backends (`CUDA`, `ROCM`, `MPS`, `XPU`, `DIRECTML`, `CPU`, no custom engine) | Isolated per backend | **Single unified pool (explicit whitelist)** |
| Allowlisted external engines (`CROWDGPT_UNIFIED_ENGINES`, default `crowdgpt-v2` on `v1.7`, backends `CUDA`/`ROCM`/`VULKAN`/`METAL`/`CPU`) | Isolated per engine & backend | **Single unified pool alongside desktop PyTorch (`CROWDGPT_UNIFIED_ENGINES=none` to isolate)** |
| `crowdgpt-burn` (`BURN-*`) backends | Isolated per Burn backend (`fp32`/`torch`) | **Isolated per Burn backend with legacy targets (unchanged)** |
| GPU arch / compute cap / card model | Isolated; fallback forces `fp32`; `_force_fp32_arch` forces Hopper/Blackwell DC/unknown to `fp32` | **No isolation; `_force_fp32_arch` only guards pre-Ampere non-BF16 CUDA (`pascal`/`turing`/`volta`)** |
| Precision (`bf16` / `fp32`) | Forced pool-wide `fp32` on mismatch | **Pool `targetAutocast="any"`, resolved per client in task payload (`bf16`/`fp32`, or `"any"` on MPS)** |
| Optimizer (`adamw8bit` / `adamw_fp32`) | Forced pool-wide `adamw_fp32` on mismatch | **`targetOptimizer="any"`** (each client uses native optimizer) |
| DeltaNet kernel (`fla` / `torch` / `metal`) | Forced pool-wide `torch` on mismatch | **Pool `targetDeltaNetKernel="auto"`, resolved per client (`fla`/`torch`, or `"auto"` on MPS)** |
| Compiled vs. eager (`X-Client-Compiled`) | Separated until fallback | **Unified immediately** |
| Same-actor / same-IP anti-Sybil guard | Strictly enforced | **Strictly enforced (unchanged)** |
| Engram presence (`X-Client-Engram`) | Must match | **Must match (unchanged)** |
| Unlisted alternative engines (`X-Client-Engine`, e.g. `crowdgpt-rs`) | Isolated per engine | **Isolated per engine (unchanged)** |
| WebGPU browser tabs | Isolated (opt-in `desktop-v2` fallback) | **Unchanged** |
| Operator override `CROWDGPT_POOL_BF16=off` | Forces `fp32` + `torch` | **Still forces `fp32` + `torch` (disables unified mode)** |
| Operator kill-switch | N/A | **`CROWDGPT_UNIFIED_POOL=0`** restores legacy behavior; **`CROWDGPT_UNIFIED_ENGINES=none`** isolates external engines |

### Zero client upgrade required

Existing deployed Crowd-v1.7 clients work without modification because unified pooling applies strictly to whitelisted desktop PyTorch backends (never `BURN-*`, `crowdgpt-rs`, or `WEBGPU`) and `_build_task_payload` resolves each member's task payload to its own advertised native path:

- **Precision:** BF16-native CUDA/ROCm/XPU peers receive `targetAutocast="bf16"`; FP32-native or heterogeneous `--gpus` CUDA rigs (which advertise `X-Client-Autocast: fp32`) and pre-Ampere Pascal/Turing/Volta GPUs receive `targetAutocast="fp32"` (preventing GPU 1 or math-SDPA OOMs); Apple Silicon MPS receives `targetAutocast="any"` so `rounds.py` keeps `allow_bf16_saved_acts=True` (`ckpt=0/28`).
- **Optimizer:** `task_meta._cohort_optimizer(...)` treats `targetOptimizer == "any"` as `None` (each device's native optimizer: `AdamW8bit`, `MpsAdamW8bit`, or FP32 `AdamW`).
- **DeltaNet kernel:** CUDA/ROCm peers receive their own advertised `targetDeltaNetKernel` (`"fla"` or `"torch"`, or `"torch"` when `fp32`), keeping deployed R9700 opt-in fast profiles (`r9700.py`, which checks `model.deltanet_kernel == "fla"`) and client `[COHORT] DeltaNet` logs intact; MPS receives `"auto"` (preserving `deltanet_metal`).

### Throughput pacing & speed-affinity pairing

- **Per-member native throughput pacing:** `_measured_tok_s(hw, "any")` resolves each member's own native `autocast` (`tok_s_bf16` for BF16-native GPUs, `tok_s_fp32` for FP32-native devices), and `_force_fp32_arch` no longer overwrites native-BF16 datacenter/MI350X GPUs to `"fp32"` under unified mode so their `tok_s_bf16` measurements are used for pacing, speed matching, and rescue seats.
- **Speed-affinity matching (zero starvation):**
  - Peers within `<= 2×` measured native throughput are ranked in **Tier 0** (pure FIFO order).
  - Measured peers within `2×–4×` (`CROWDGPT_SPEED_MATCH_MAX_RATIO`, default `4.0`) and unmeasured non-CPU GPUs are ranked in **Tier 1** (pair immediately when no Tier 0 peer is waiting, without holding brand-new unmeasured GPUs against measured GPUs).
  - Extreme speed mismatches (`> 4×`) and GPU/CPU mismatches (**Tier 2**) hold for up to `CROWDGPT_MATCH_FALLBACK_S` (`90 s`) to give closer-speed peers a chance, then pair cleanly anyway. The speed hold turns off near round end, and any pool waiting past `STARVED_ADMIT_S` (`600 s`) jumps to Tier 0 so slow nodes never starve.

---

## 3. Study 1: Cross-Generation NVIDIA & Cross-Vendor AMD ROCm ↔ NVIDIA CUDA (`49 / 49 PASS`)

**Protocol:** Exact CrowdGPT `main` (`59649f24`), pinned `CrowdGPT/Crowd-v1.7` checkpoint `df3cbee6c7a3ff75f9ff68e35ca139558a6ed734` (`CE ≈ 2.91`), `CrowdGPT/CrowdGPT-v2-600B` `chunk_0000.bin`, `bs=2`, `sl=4096`, `accum=8`, `lr=4e-4`, `warmup=10`, `AdamW8bit`, BF16 autocast, `torch.compile`, fresh process per variant, FP64 Gram matrix over server-decoded SPK3 payloads.

### Snapshots collected

| Tag | GPU (Arch) | Backend / PyTorch | Kernel | `ckpt` | `tok/s` (600u) | `CE` (600u) | `CE` (896u) | `‖dense‖` (896u) |
|---|---|---|---|---|---:|---:|---:|---:|
| `rocm_mi350x:fla` | AMD Instinct MI350X (`gfx950`) | ROCm `2.12.0+rocm7.14.1` | FLA | 0/28 | 45,403 | 2.912224 | 2.902022 | 82.7257 |
| `rocm_mi350x:torch` | AMD Instinct MI350X (`gfx950`) | ROCm `2.12.0+rocm7.14.1` | Torch | 0/28 | 15,291 | 2.912219 | 2.902047 | 82.7414 |
| `sm120_5060ti:fla` | NVIDIA RTX 5060 Ti (`sm_120`) | CUDA `2.14.1+cu130` | FLA | 21/28 | 4,023 | 2.912231 | 2.902058 | 82.7413 |
| `sm120_5060ti:torch` | NVIDIA RTX 5060 Ti (`sm_120`) | CUDA `2.7.0+cu128` | Torch | 25/28 | 3,535 | 2.912264 | 2.902052 | 82.7084 |
| `sm89_4060ti:fla` | NVIDIA RTX 4060 Ti (`sm_89`) | CUDA `2.7.0+cu128` | FLA | 21/28 | 3,374 | 2.912354 | 2.902155 | 82.6930 |
| `sm89_4060ti:torch` | NVIDIA RTX 4060 Ti (`sm_89`) | CUDA `2.7.0+cu128` | Torch | 25/28 | 3,010 | 2.912359 | 2.902186 | 82.7062 |
| `sm86_3060:fla` | NVIDIA RTX 3060 (`sm_86`) | CUDA `2.7.0+cu128` | FLA | 28/28 | 2,286 | 2.912824 | 2.902612 | 82.7568 |
| `sm86_3060:torch` | NVIDIA RTX 3060 (`sm_86`) | CUDA `2.7.0+cu128` | Torch | 28/28 | 2,151 | 2.912813 | — | — |

### Key pairwise SPK3 cross-check results (all 28 pairs at 600u + all 21 pairs at 896u passed)

| Comparison Category | Representative Pair | 600u SPK3 cos | 896u SPK3 cos | 896u `norm_ratio` | 896u `ctrl_cos` | Verdict |
|---|---|---:|---:|---:|---:|---|
| ROCm ↔ CUDA (same kernel) | `MI350X:fla` vs `RTX 5060 Ti:fla` | **0.946817** | **0.940858** | 1.000148 | 0.993296 | **PASS** |
| ROCm ↔ CUDA (cross kernel) | `MI350X:fla` vs `RTX 5060 Ti:torch` | **0.945974** | **0.940767** | 1.000216 | 0.994021 | **PASS** |
| ROCm ↔ CUDA (Ada) | `MI350X:fla` vs `RTX 4060 Ti:fla` | **0.941399** | **0.936448** | 1.000448 | 0.993305 | **PASS** |
| ROCm ↔ CUDA (Ada, cross kernel) | `MI350X:fla` vs `RTX 4060 Ti:torch` | **0.936960** | **0.930938** | 1.000327 | 0.991551 | **PASS** |
| ROCm ↔ CUDA (Ampere, lowest pair) | `MI350X:torch` vs `RTX 3060:fla` | **0.915457** | **0.908777** | 1.000216 | 0.986295 | **PASS** |
| CUDA Blackwell ↔ Ada | `RTX 5060 Ti:fla` vs `RTX 4060 Ti:fla` | **0.941991** | **0.935292** | 1.000596 | 0.993147 | **PASS** |
| CUDA Ada ↔ Ampere | `RTX 4060 Ti:fla` vs `RTX 3060:fla` | **0.929913** | **0.922965** | 1.000800 | 0.990332 | **PASS** |
| CUDA Blackwell ↔ Ampere | `RTX 5060 Ti:fla` vs `RTX 3060:fla` | **0.919167** | **0.911571** | 1.000204 | 0.988073 | **PASS** |
| Same-GPU cross-kernel (ROCm) | `MI350X:fla` vs `MI350X:torch` | **0.948010** | **0.942817** | 1.000136 | 0.992273 | **PASS** |
| Same-GPU cross-kernel (CUDA) | `RTX 5060 Ti:fla` vs `RTX 5060 Ti:torch` | **0.946187** | **0.940422** | 1.000363 | 0.993831 | **PASS** |

- **Summary:** **49 / 49 PASS** (`600u` range `0.9145–0.9480`; `896u` range `0.9088–0.9428`; `norm_ratio <= 1.0008`; decay from 600 → 896 microsteps is only `-0.005` to `-0.008`).

---

## 4. Study 2: Cross-Precision (BF16 vs. FP32), Cross-Kernel & Cross-Optimizer (`20 / 20 PASS`)

**Protocol:** Same pinned checkpoint (`df3cbee6c7`) and data (`chunk_0000.bin`) on a single **NVIDIA RTX 4090 (`sm_89`)**, `torch 2.7.0+cu128`, `fla-core 0.6.2`, `bitsandbytes 0.51.0`, **`allow_tf32=False` (strict IEEE FP32)**, fresh subprocess per variant, snapshots at `600` and `896` microsteps.

### Variants

| Tag | Precision | DeltaNet | Optimizer (`opt_cls`) | `ckpt` | `tok/s` (896u) | `CE` (896u) | `‖dense‖` (896u) |
|---|---|---|---|---|---:|---:|---:|
| `bf16_fla_8bit` | BF16 | FLA | `AdamW8bit` | 10/28 | 9,601 | 2.902242 | 82.7192 |
| `bf16_fla_fp32` | BF16 | FLA | FP32 `AdamW` | 15/28 | 9,541 | 2.902882 | 82.5998 |
| `bf16_torch_8bit` | BF16 | Torch | `AdamW8bit` | 12/28 | 6,718 | 2.902260 | 82.6805 |
| `fp32_torch_8bit` | FP32 (`tf32=False`) | Torch | `AdamW8bit` | 21/28 | 2,730 | 2.901773 | 82.7401 |
| `fp32_torch_fp32` | FP32 (`tf32=False`) | Torch | FP32 `AdamW` | 24/28 | 2,704 | 2.902398 | 82.6336 |

### Complete 20-pair SPK3 matrix (`10` pairs @ 600u + `10` pairs @ 896u)

| Pair | Axes Mismatched | 600u SPK3 cos | 896u SPK3 cos | 896u `norm_ratio` | 896u `ctrl_cos` | Verdict |
|---|---|---:|---:|---:|---:|---|
| `bf16_fla_fp32` vs `fp32_torch_fp32` | Precision + Kernel | **0.955144** | **0.949853** | 1.000481 | 0.994290 | **PASS** |
| `fp32_torch_8bit` vs `fp32_torch_fp32` | Optimizer | **0.951549** | **0.945840** | 1.002413 | 0.987998 | **PASS** |
| `bf16_fla_8bit` vs `bf16_torch_8bit` | Kernel | **0.948005** | **0.942053** | 1.000441 | 0.989831 | **PASS** |
| `bf16_fla_8bit` vs `bf16_fla_fp32` | Optimizer | **0.947024** | **0.940968** | 1.002633 | 0.986706 | **PASS** |
| `bf16_fla_fp32` vs `bf16_torch_8bit` | Kernel + Optimizer | **0.946877** | **0.939888** | 1.002190 | 0.985768 | **PASS** |
| `bf16_torch_8bit` vs `fp32_torch_fp32` | Precision + Optimizer | **0.934296** | **0.926991** | 1.001708 | 0.985554 | **PASS** |
| `bf16_fla_8bit` vs `fp32_torch_fp32` | **ALL THREE** (`bf16/fla/8bit` vs `fp32/torch/32bit`) | **0.933835** | **0.928062** | 1.002150 | 0.985927 | **PASS** |
| `bf16_fla_fp32` vs `fp32_torch_8bit` | **ALL THREE** (`bf16/fla/32bit` vs `fp32/torch/8bit`) | **0.933549** | **0.928496** | 1.002896 | 0.985332 | **PASS** |
| `bf16_torch_8bit` vs `fp32_torch_8bit` | Precision | **0.930350** | **0.925187** | 1.000704 | 0.985436 | **PASS** |
| `bf16_fla_8bit` vs `fp32_torch_8bit` | Precision + Kernel | **0.929851** | **0.925061** | 1.000262 | 0.986862 | **PASS** |

- **Takeaway:** A BF16+FLA+8-bit GPU (`9,601 tok/s`) cross-checks directly against a strict IEEE FP32+Torch+32-bit peer (`2,704 tok/s`) at **`SPK3 cos = 0.9281`** (`norm_ratio = 1.0022`) over `7.34M` tokens — eliminating any need to downgrade the BF16 card by 3.5× to FP32.

---

## 5. Study 3: Independent SENECA Community & Lab Benchmarks (`9 / 9 PASS`)

Source: [seneca-lm.net](https://seneca-lm.net/?study=community&metric=tok_s#results) (`community.json` & `results.json`, 2026-12-25). All 9 volunteer GPUs trained Crowd-v1.7 in **BF16** for `24` and `600` microsteps (`bs=2, sl=4096, accum=8`) against an earlier high-loss checkpoint (`1513f2fcbd`, `CE ≈ 4.15`) and were cross-checked by the CrowdGPT server against a single reference **AMD Radeon AI PRO R9700** (`ROCm`, `ckpt=24`, `chunk=128`, `3,215 tok/s`).

| GPU | OS / Backend | Kernel | Compiled | Serial | `ckpt` / `chunk` | `tok/s` (600u) | 600u Cosine | `norm_ratio` | Verdict |
|---|---|---|---|---|---|---:|---:|---:|---|
| **NVIDIA A100** (`sm_80`) | Linux CUDA | FLA | yes | no | 16 / 512 | 13,118 | **0.865109** | 1.00083 | **PASS** |
| **NVIDIA RTX 5090** (`sm_120`) | Linux CUDA | FLA | yes | no | 16 / 512 | 12,822 | **0.861198** | 1.00056 | **PASS** |
| **NVIDIA RTX 5080** (`sm_120`) | Windows CUDA | FLA | yes | no | 28 / 256 | 6,546 | **0.865977** | 1.00104 | **PASS** |
| **NVIDIA RTX 3090** (`sm_86`) | Linux CUDA | FLA | yes | no | 28 / 256 | 5,274 | **0.847791** | 1.00143 | **PASS** |
| **AMD RX 9070 XT** (RDNA4) | Windows ROCm | FLA | **no** | no | 28 / 128 | 4,023 | **0.867599** | 1.00064 | **PASS** |
| **NVIDIA RTX 3070** (`sm_86`) | Linux CUDA | FLA | **no** | **yes** | 28 / 128 | 1,376 | **0.850007** | 1.00771 | **PASS** |
| **NVIDIA RTX 3080** (`sm_86`) | Linux CUDA | **Torch** | **no** | **yes** | 28 / 128 | 1,316 | **0.876569** | 1.00666 | **PASS** |
| **NVIDIA RTX 3060** (`sm_86`) | Linux CUDA | **Torch** | **no** | **yes** | 28 / 256 | 1,247 | **0.856223** | 1.00075 | **PASS** |
| **NVIDIA RTX 4060** (`sm_89`) | Linux CUDA | FLA | **no** | **yes** | 28 / 64 | 1,113 | **0.863928** | 1.00846 | **PASS** |
| *Same-GPU R9700 control* | *Linux ROCm* | *FLA* | *—* | *no* | *8 / 1024 vs 24 / 128* | *3,709* | ***0.872550*** | *1.00166* | ***PASS*** |

### Key findings added by SENECA's data
- **Same-GPU control matches cross-vendor cosine:** Changing only activation checkpointing and loss chunk size on the **exact same R9700** produced `cos = 0.8726` — indistinguishable from cross-vendor NVIDIA A100/5090/5080/4060/3080 vs. AMD R9700 (`0.848–0.877`).
- **Additional axes validated:** Windows vs. Linux, `torch.compile` vs. eager, `serial_cohort_rows=True` vs. full batch, loss chunks `64` through `1024`, and consumer AMD RDNA4 (`R9700` / `RX 9070 XT`).
- **Why SENECA cosines are `0.85–0.88` vs. `0.91–0.95` in Studies 1–2:** SENECA tested an earlier high-loss checkpoint (`CE ≈ 4.15` vs. `2.91`), where steeper early-training curvature amplifies minor floating-point order differences. Even on that harder early checkpoint, every single pair passes `cos >= 0.50` by `>= +0.348`.

---

## 6. Study 4: Apple Silicon MPS (`M1 Max`) vs. NVIDIA CUDA (BF16 & FP32) (`5 / 5 PASS`)

**Protocol:** Exact CrowdGPT `main` (`59649f24`), pinned `df3cbee6c7` + `chunk_0000.bin`, Apple M1 Max (32-core GPU, 64 GB unified memory, `torch 2.16.0`), native MPS fast path (`fp32`, `bf16_acts=True`, `ckpt=0/28`, `attn=mlx_metal`, `deltanet_metal`, `MpsAdamW8bit`, steady `~760 tok/s`, `28.5 GiB` Metal driver peak).

### Trajectory tracking vs. RTX 4090 strict IEEE FP32 (`fp32_torch_8bit`)

| Opt step (Microsteps) | M1 Max MPS `avg_CE` | RTX 4090 FP32 `avg_CE` | `|ΔCE|` |
|---|---:|---:|---:|
| `opt 15` (`120` micro) | `2.720034` | `2.720038` | `0.000004` |
| `opt 30` (`240` micro) | `2.789644` | `2.789644` | `0.000000` |
| `opt 45` (`360` micro) | `2.844591` | `2.844594` | `0.000003` |
| `opt 60` (`480` micro) | `2.906555` | `2.906559` | `0.000004` |
| `opt 75` (`600` micro) | `2.911897` | `2.911900` | `0.000003` |

### 600-microstep (`opt 75`, 4.92M tokens) SPK3 cross-check vs. all 5 RTX 4090 variants

| Pair (Apple M1 Max MPS vs. NVIDIA RTX 4090) | Axes Mismatched | 600u SPK3 cos | `norm_ratio` | `rel_L2` | `ctrl_cos` | `CE_diff` | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `mps_m1max_8bit` vs `fp32_torch_8bit` | Vendor/Backend + Metal GDN/MLX + `bf16_acts` | **0.958581** | 1.000091 | 0.2878 | 0.996379 | 0.000002 | **PASS** |
| `mps_m1max_8bit` vs `fp32_torch_fp32` | Backend + Metal + Optimizer (`8bit` vs `32bit`) | **0.951636** | 1.003286 | 0.3115 | 0.986743 | 0.000547 | **PASS** |
| `mps_m1max_8bit` vs `bf16_fla_fp32` | **ALL FOUR** (Backend + Precision + Kernel + Optimizer) | **0.933323** | 1.004034 | 0.3659 | 0.983115 | 0.001167 | **PASS** |
| `mps_m1max_8bit` vs `bf16_torch_8bit` | Backend + Precision (`fp32` vs `bf16`) + Metal | **0.930486** | 1.000827 | 0.3730 | 0.987918 | 0.000613 | **PASS** |
| `mps_m1max_8bit` vs `bf16_fla_8bit` | Backend + Precision + Kernel (`metal` vs `fla`) | **0.929780** | 1.000671 | 0.3749 | 0.987540 | 0.000570 | **PASS** |

- **Takeaway:** Apple Silicon MPS with its full Metal fast path (`mlx_metal`, `deltanet_metal`, `bf16_acts=True`, `MpsAdamW8bit`) agrees with NVIDIA CUDA FP32 at **`0.9586`** and with NVIDIA CUDA BF16+FLA at **`0.9298–0.9333`** — confirming MPS can safely share the single unified pool without disabling `bf16_acts` or downgrading CUDA peers.

---

## 7. Study 5: Cross-Engine Rust `crowdgpt-v2` ↔ PyTorch ROCm (`100% PASS`)

**Protocol:** Live 1.01B Crowd-v1.7 architecture (`bs=1, sl=4096, accum=4`, `16` optimizer steps = `64` microsteps = `262,144` real `CrowdGPT/CrowdGPT-v2-600B` `chunk_0000.bin` tokens, `embShared=0.1` / `deltaSchema="embproj1"`, `SPK3` control codec, `lr=4e-4`, `warmup=4`) run on AMD Radeon AI PRO R9700 (`32 GB`), comparing Rust `crowdgpt-v2/0.1.1` (Vulkan F16 with `GpuAdamW` and `--vram-gb 14` `HostAdamW`) directly against PyTorch ROCm (`BF16 FLA`, `BF16 Torch`), plus an earlier 4-opt-step sweep covering `FP32 Torch` and `BF16 FLA + AdamW8bit`.

### 16-optimizer-step (`262,144` real tokens, `embproj1` + `SPK3`) cross-engine matrix

| Pair (`crowdgpt-v2` Rust vs. PyTorch ROCm) | Axes Mismatched | Dense SPK3 cos | `norm_ratio` | `embed_tokens` cos | `deltanet` cos | Wall Time | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `rust_vk_gpu_opt` (Vulkan F16 `GpuAdamW`) vs `pt_bf16_fla_proj` | Engine + Backend + Precision + Kernel | **0.97326** | 1.0000 | 0.98738 | 0.96849 | 84.9s vs 142.9s (`1.68×`) | **PASS** |
| `rust_vk_gpu_opt` (Vulkan F16 `GpuAdamW`) vs `pt_bf16_torch_proj` | Engine + Backend + Precision | **0.97107** | 1.0000 | — | — | 84.9s | **PASS** |
| `rust_vk_host_opt` (Vulkan F16 `HostAdamW`, 14 GB) vs `pt_bf16_fla_proj` | Engine + Backend + Precision + Kernel + Offload | **0.96768** | 1.0000 | 0.98698 | — | 116.6s vs 142.9s | **PASS** |
| `rust_vk_host_opt` (Vulkan F16 `HostAdamW`, 14 GB) vs `pt_bf16_torch_proj` | Engine + Backend + Precision + Offload | **0.96539** | 1.0000 | — | — | 116.6s | **PASS** |
| `rust_vk_gpu_opt` vs `rust_vk_host_opt` | Optimizer placement (`GpuAdamW` vs `HostAdamW`) | **0.97078** | 1.0000 | 0.99261 | — | — | **PASS** |
| *Reference `pt_bf16_fla_proj` vs `pt_bf16_torch_proj`* | *PyTorch FLA vs PyTorch Torch* | ***0.98524*** | *1.0000* | — | — | — | ***PASS*** |

- **Additional 4-opt-step (`65,536` real tokens) checks:** `rust_vk_f16` vs `pt_fp32_torch` = **`0.98660`** (`norm_ratio = 1.0000`), `rust_vk_f16` vs `pt_bf16_fla_8bit` (`AdamW8bit`) = **`0.93167`** (`norm_ratio = 1.0121`), and `rust_vk_fp32` vs `pt_fp32_torch` (`T=512`) = **`0.99992`** (`norm_ratio = 1.0000`).
- **Takeaway:** Once `crowdgpt-v2/0.1.1` implements Crowd-v1.7's `embproj1` embedding-row projection, `SPK3` FP32 control tensors, and native `targetAutocast` mapping, its updates agree with PyTorch BF16 FLA/Torch at **`0.965–0.973`** (`norm_ratio = 1.0000`) — exceeding even the cross-vendor PyTorch studies — so allowlisting `crowdgpt-v2` in `CROWDGPT_UNIFIED_ENGINES` lets early opt-in Rust volunteers pair immediately across the whole Crowd-v1.7 fleet without waiting for another Rust peer or forcing downgrades.

---

## 8. Combined Coverage Matrix

| Axis Tested | Source | Pairs | Min SPK3 cos | Max `norm_ratio` | Pass Rate |
|---|---|---:|---:|---:|---|
| NVIDIA cross-gen BF16 (`sm_80`/`sm_86`/`sm_89`/`sm_120`) | Study 1 + SENECA | 28+ | 0.8478 | 1.0085 | **100%** |
| AMD ROCm (`CDNA4` & `RDNA4`) ↔ NVIDIA CUDA | Study 1 + SENECA | 34 | 0.8478 | 1.0085 | **100%** |
| Apple Silicon MPS (`M1 Max`) ↔ NVIDIA CUDA (`BF16`/`FP32`) | Study 4 | 5 | 0.9298 | 1.0040 | **100%** |
| Rust `crowdgpt-v2` (Vulkan F16 `GpuAdamW`/`HostAdamW`) ↔ PyTorch (`BF16`/`FP32`/`8-bit`) | Study 5 | 12+ | 0.9317 | 1.0121 | **100%** |
| BF16 vs. strict IEEE FP32 (`tf32=False`) | Studies 2, 4 & 5 | 16+ | 0.9251 | 1.0040 | **100%** |
| `fla-core` Triton vs. pure-PyTorch / Metal / CubeCL DeltaNet | Studies 1–2, 4–5 + SENECA | 42+ | 0.8562 | 1.0067 | **100%** |
| `AdamW8bit` vs. FP32 `AdamW` | Studies 2, 4 & 5 | 15+ | 0.9270 | 1.0121 | **100%** |
| Windows vs. Linux / compiled vs. eager / serial vs. full batch | SENECA | 9 | 0.8478 | 1.0085 | **100%** |
| Full-stack mismatch (Engine/Backend + Precision + Kernel + Optimizer) | Studies 2, 4 & 5 | 10+ | 0.9281 | 1.0121 | **100%** |
