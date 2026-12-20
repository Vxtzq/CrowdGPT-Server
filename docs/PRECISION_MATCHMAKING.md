# Measure whether compatible BF16 pairs should win an early matchmaking tie

**Design proposal for CrowdGPT-Server · Review before implementation**

**Decision requested.** Instrument one narrow choice in the two-member matcher. Initially record the alternative while always assigning the current winner. Consider a limited activation experiment only if these choices occur often enough to measure and the queue data supports it. Leave all precision rules, compatibility checks, credit and verification thresholds intact.

This patch contains a design and a [deterministic offline replay](../tools/replay_precision_ties.py). It does not change server behavior, environment defaults, the task schema, the client or the database. Source references use [server revision 8479392](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py).

## Why a BF16-capable card can receive FP32

An observed RTX 4090 completed both FP32 and BF16 assignments. One FP32 attempt slowed severely under memory pressure. After a client-side restart with a smaller memory limit, three completed FP32 assignments ran at 3,713, 4,450 and 4,543 tokens/s. A BF16 assignment ran at 9,793. The tasks, optimizer state and workloads varied. These client observations motivate investigation. They reveal neither the other participant's hardware nor the server decision branch. They cannot measure the effect of a matchmaking change.

There are three distinct decisions.

1. **What the client offers.** The [client hardware headers](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/client_headers.py#L12-L53) distinguish autocast, optimizer preference, optimizer capabilities and compute capability. Heterogeneous local devices can advertise FP32. The [server's request path](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L9559-L9603) normalizes fields, may infer a missing compute capability and applies [architecture-specific FP32 policy](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L3906-L4028). Keep those overrides. A GPU model name alone cannot authorize BF16.
2. **Who can pair.** Under [the default architecture policy](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L2382-L2391) BF16 matching requires compatible architecture and compute capability. Strict mode also checks card class. The [compatibility predicate](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4061-L4131) is asymmetric. An FP32 pool can accept a BF16 arrival immediately. An FP32 arrival cannot enter a BF16 pool by the native route. Fallback can later permit additional pairings under the existing constraints.
3. **What both members run.** The [pool target resolver](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4148-L4172) can require shared FP32 for an FP32 member, mixed compute capabilities, policy restrictions or the pool's creation signature. The [optimizer resolver](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L3049-L3066) separately selects shared optimizer state. FP32 execution with an 8-bit optimizer is valid. Each client's [assignment handling](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/training/rounds.py#L106-L155) must continue to follow the agreed precision.

An FP32 task may therefore be correct even for a fast modern card. This proposal addresses only the case where an equally eligible BF16 partner is **already waiting**. A single eligible FP32 partner still gets the immediate match.

## The specific choice to measure

The [candidate scan](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4617-L4742) handles existing assignments and rescue before the ordinary ranking. After eligibility checks, the ascending key is

```text
(uses_fallback, different_or_unknown_cc, optimizer_penalty,
 autocast_rank, negative_member_count, created_at)
```

The first three fields already reward strict, same-capability, optimizer-compatible matches. [Autocast rank](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4132-L4147) then prefers FP32, BF16 and other in that order. The later fields prefer fuller and then older pools. Merely reversing the precision rank would change choices with older waiters, missing data and other fleet configurations. Keep the current winner as the baseline and evaluate a possible exception after the existing scan.

### A reachable three-arrival example

Three distinct contributors advertise CUDA, the same known architecture and compute capability, compatible Engram and compile modes, batch 2 and 8-bit AdamW. `B` means BF16, `F` means FP32. The declarations are synthetic and refer to effective settings after server policy.

| Time | Arrival | What the native matcher can do |
|---:|---|---|
| 0 s | B₁ | Create a forming BF16 pool. |
| 1 s | F₂ | Cannot natively join B₁. Create a separate FP32 pool. |
| 2 s | B₃ | Can join either. The first three key fields are equal. FP32 wins today, even though B₁ has waited longer. |

Today F₂ and B₃ start FP32 and B₁ waits. Under the proposal B₁ and B₃ start BF16 and F₂ waits. No one is told to run an unsupported dtype. **The choice redistributes waiting time.** If the next arrival is F₄, the proposed rule also pairs F₂ and F₄. The current rule would leave B₁ and F₄ waiting until another eligible event.

## Candidate policy

Add a proposed server-only setting `CROWDGPT_PRECISION_TIE_POLICY` with `off` as the default, `observe` for comparison without assignment changes, and `prefer` for a later limited experiment. These controls would require implementation. For unknown values use `off`. The existing `CROWDGPT_POOL_BF16` and [`CROWDGPT_MATCH_FALLBACK_S`](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L2456-L2460) remain authoritative.

### Preconditions for a different winner

- Start only from the list the current matcher admits. Preserve [distinct-actor checks](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L1780-L1802), locks, existing solo exclusion, same-round validity, backend and Engram restrictions, native compile compatibility, [rescue seats](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L5273-L5345) and [overflow policy](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/pool_policy.py). Do not add candidates.
- Limit the first experiment to Crowd-v1.6 and ordinary non-power requests for two-person pools, `arch` or `strict` mode, positive fallback wait and effective BF16 on CUDA. Skip rescue, overflow, multi-member or committed pools, active tasks, ambiguous state and any case involving a starved eligible peer. Preserve power-solo handling. Keep [Crowd-v1.7 and its DeltaNet kernel rules](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4174-L4210) on baseline behavior. A ten-field signature is outside this experiment. An already waiting solo may re-poll under its original waiting age. Never reset its clock.
- Require two current-round, one-member forming pools whose stored signatures agree with their members' current normalized hardware. Require known matching compute capability, architecture, Engram setting, compile flag, and the same explicit optimizer preference with known capability flags. In strict mode require the same server card class. Exclude legacy or incomplete signatures from the preference. Legacy clients retain today's eligibility.
- Require the incumbent to be a native FP32 match. Evaluate both hypothetical memberships with the existing target functions using fresh member lists. The alternative must be native, propose BF16, share the incumbent's projected optimizer, and tie on the first three ranking fields. Do not assume a forming pool's label guarantees the target after joining.
- The candidate BF16 pool must be at least as old as the winning FP32 pool. Both pools, both waiting members and the incoming client must be younger than `min(30 seconds, configured fallback wait)`. At the exact boundary keep today's decision. Thirty seconds is a trial parameter. A fallback setting of zero disables the experiment. Avoid special treatment whenever clocks or ages are invalid.
- Leave the winner unchanged whenever any check fails. Among remaining alternatives use the current ordering, including stable handling of equal creation times. Never deliberately hold an available match to wait for a future BF16 arrival.

The request parser can infer compute capability and supplies defaults for some legacy fields. A nonempty normalized value does not prove that a client sent it. For a production trial track input presence separately in memory and require explicit, parseable fields for preference if provenance is uncertain. Treat an absent flag as ineligible for the preference without changing existing compatibility defaults.

### Integration sketch

```text
baseline = min(existing_candidates, key=existing_priority)
if policy == off or request_is_exempt:
    return baseline
alternative = eligible_precision_alternative(baseline, existing_candidates, request, now)
record_aggregate_reason(baseline, alternative)
if policy == observe or alternative is absent:
    return baseline
return alternative
```

Use one captured time and the existing pool lock. Keep projections read-only. Compute the cheap filters in the existing linear scan or one additional linear pass. Run expensive waiter checks only on the two finalists. Avoid network, database or blocking metric calls inside the lock. If observation fails, proceed with the baseline. Keep the actual join, persistence, [activation and failed-join rollback](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4741-L4800) in one existing path. Log the actual decision reason instead of the fixed `fp32-first` description when the experiment is active.

Changing a partner can also change the assignment's length or likelihood of activation. Keep [VRAM sizing, slowest-member throughput and round-boundary caps](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4212-L4371), optimizer, data selection, batch, LR, warmup and seed rules intact. Before activation testing, factor a side-effect-free check for the remaining round budget. Veto a swap that makes a viable baseline pair fail the minimum-work guard. Never open a task, consume a shard or mutate a pool while observing alternatives. Recheck feasibility during normal activation.

## Reproduce the policy comparison

Run from a trusted checkout with Python 3.11+ and assertions enabled.

```sh
python -I -B tools/replay_precision_ties.py
```

The replay uses [the repository's isolated matcher fixture](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/tests/test_pool_stability_and_matchmaking.py#L153-L212). That fixture extracts the real matcher, compatibility checks and target functions from the pinned source. The candidate adapter intercepts only the final priority selection inside the test namespace. It never patches the running service. The baseline uses the unmodified selection.

All 729 possible six-arrival sequences over three symbols are enumerated once. Each arrival is a different synthetic person one second after the previous arrival. B and F have the same RTX 4090 class and `sm_89` with different precision declarations. G declares BF16 on an RTX 3090 class with `sm_86`. All advertise the same optimizer and compile settings. Every sequence starts with an empty queue and ends immediately after its sixth arrival.

| Aggregate across 729 sequences | Current | Proposed | Change |
|---|---:|---:|---:|
| Pair starts in fixture | 1,770 | 1,803 | +33 |
| BF16 starts | 848 | 910 | +62 |
| FP32 starts | 922 | 893 | −29 |
| Members waiting at end | 834 | 768 | −66 |
| Waiting B / F / G | 339 / 197 / 298 | 283 / 202 / 283 | −56 / **+5** / −15 |
| Alternative chosen | 0 | 98 | +98 |

Out of 729 sequences, 36 start one additional pair, 690 start the same number and **3 start one fewer pair**. The accounting check is `2 × starts + waiting = 4,374` in both runs. The adverse sequences are `BFBFGB`, `BFBGBG` and `BFBGGB`.

In `BFBFGB`, the baseline starts F₂+B₃, F₄+G₅ and B₁+B₆. The candidate starts B₁+B₃ and F₂+F₄. That leaves G₅ and B₆, which have different compute capabilities and cannot immediately form a native BF16 pair. This is the tradeoff to measure on sparse and heterogeneous queues. Protecting older waiting pools reduces some risks but does not guarantee unchanged tail wait.

**Limits of the fixture.** These counts are deterministic examples with equal weighting of artificial sequences. The fixture stubs activation, persistence, starvation and identity checks, using distinct synthetic IP labels for the latter. It does not model inference of missing request fields, real identities, power routing, active rescue, repeated polling, cancellations, competing activity, timeouts, round boundaries, model quality, credit or acceptance. The main enumeration spans only five seconds. Independent assertions cover some older ages and fallback cases. No production frequency, GPU speed, wait-time percentile or fleet gain can be inferred.

## Rollout and evidence required

### Phase 1 — establish whether the tie is common

Use `observe` without changing assignments. Count total ordinary matching decisions, baseline FP32 starts for BF16 arrivals, decisions where a BF16 alternative existed, equal-prefix ties and candidate swaps. Use bounded aggregate reason codes such as policy disabled, precision forced, only FP32 eligible, optimizer mismatch, missing capability, older waiter protected, rescue protected and projected BF16. Separate decisions per poll from unique activated pools to avoid inflating counts for frequent pollers.

Break down results by broad backend, architecture family, precision, optimizer, compile mode and wait-age band. Include small-memory and infrequent hardware groups when sample size allows. Avoid high-cardinality labels, raw IPs, account identifiers, exact GPU strings and task payloads. Do not introduce payout logic or use self-reported speed to grant priority. If the exception is rare, keep the current policy and use the explanation counters to improve diagnostics.

Observation can tell us how often the baseline would differ. It cannot reveal how the new queue would evolve after the first different assignment. Test that separately by replaying arrivals with expiries, cancellations, re-polls and estimated task duration. Compare the existing policy and several age windows, including disabled, 10 s and 30 s. Measure the number of consecutive times a waiting FP32 client is passed over. If repeated delays are material, try a one-bypass maximum in simulation before considering activation.

### Phase 2 — prove safety in staging

| Scenario | Expected result |
|---|---|
| BF16 arrival with only an FP32 partner, or FP32 arrival with no compatible native partner | Same outcome as the existing matcher. Never force BF16. |
| `BFB` at 29 s, 30 s and a configured fallback of 10 s | A younger tie can change, equality or expiry preserves baseline. Disabled fallback disables the experiment. |
| Same architecture, different models, same compute capability | Apply existing architecture policy. Strict mode continues to enforce matching card class. |
| Different generations or missing capability, legacy headers, stale stored signature | No preference. Existing fallback and upgrade behavior still work. |
| CUDA, ROCm, XPU, MPS, DirectML, CPU and mixed backend requests | Only eligible CUDA pairs can change. Never cross backends or Engram requirements. |
| Optimizer disagreement or 8-bit support unavailable | No change to the optimizer preference or fallback. Test shared full-state AdamW after fallback. |
| Same account on different devices, shared source IP, duplicate poll or concurrent join | Original identity guard and lock remain authoritative. One actor cannot occupy both slots. No duplicate membership. |
| Power, rescue, overflow, aged waiter, forming timeout, pool size above two | Keep existing priorities and activation policy. Test real waiter state and rescue handlers, including a departing peer. |
| Near round end, rejected activation, failed persistence or process restart | No orphaned pool, reset wait clock, lost solo position, duplicate work, extra shard allocation or partial commit. |
| Equal inputs on real peers | Both receive matching precision, optimizer and task contract. Measure divergence and verifier outcomes using existing thresholds. |

Run the normal pool, rescue, XPU, budget and timing suites with the feature off and in observe mode. Assert identical winners, target payloads and state transitions against baseline. Add generated tests over arrival permutations, nonmonotonic clocks, age boundaries, incomplete flags and downgrades. Benchmark lock hold time with many forming pools and waiters. The offline adapter is a review aid. Production should use a named pure selector with explicit inputs and tests.

### Phase 3 — controlled activation only after review

Because requests share a queue, individual request randomization can contaminate both arms. Use an isolated staging deployment first, then comparable time blocks on a small, explicitly enabled deployment. Preserve existing assignments across switches. Identify carryover from pools created under the previous mode. Include peak and off-peak periods. Predefine minimum observations for each affected group and compare uncertainty over independent time blocks. Do not promote if data is too sparse.

| Measure | How to read it |
|---|---|
| Accepted useful tokens per wall-clock hour | Count a verified cohort's accepted work once. Include queue time, failures, rejected work and restarts in the observation period. Match by workload and active capacity. |
| Wait and fairness | Track median, p95, p99, time to activation, fraction still waiting at 30 and 90 s, cancellations, repeat bypasses and starvation. Include unfinished waits as censored observations. Report FP32-only and rare cards separately. |
| Integrity and reliability | Measure agreement failures per completed comparison, rescue use, expiry, aborted work, invalid assignments, refusals and rejected activations. Track successful credit under existing rules. |
| Operational cost | Compare p95 request latency, pool lock hold time, candidate counts and observation overhead. Keep diagnostics bounded. |

**Suggested pilot criteria for maintainer review.** Immediately disable on an eligibility violation, a duplicate assignment, a task-contract mismatch or a verifier regression attributable to the change. Pause for investigation if FP32-only p95 wait grows by more than 10% and 5 seconds, if abandonment or timeout rises by 0.5 percentage points in a covered group, or if aggregate accepted work declines. Require evidence of improved accepted work with stable subgroup outcomes before widening. These are proposed thresholds and require calibration against baseline variance. A higher BF16 share alone is insufficient.

**Rollback.** Set the proposed control to `off` for subsequent decisions, restoring the current ranking. If startup configuration requires a restart, use the existing safe deployment procedure. Do not dissolve ongoing pairs, change assigned precision, reset wait ages or reissue work. Compare baseline outcome counters after rollback.

## Preserve the per-precision throughput work already in main

The [current client](https://github.com/Vxtzq/CrowdGPT/blob/e32c991f5888b3f69c6d08b860ce5e81993a67fe/crowdgpt/client/transfer/client_headers.py#L75-L86) sends per-precision speed estimates plus a legacy rate. The [current server](https://github.com/Vxtzq/CrowdGPT-Server/blob/8479392bce027336147640edccb86d73ba6af768/server.py#L4212-L4261) prefers the assigned precision's measurement. An FP32 request with only a BF16 measurement falls back to an unmeasured rate. Keep the slowest member and remaining-round budget binding. A live 9,793 tokens/s and an older 4,210 tokens/s legacy estimate can coexist. Neither reveals which partner was available.

Do not add another rate header or rank contributors by speed. Changing the partner can change the projected precision and thus the step budget. In staging, compare each proposed pair with its own resolved target using the current throughput and round-cap functions. Verify that a BF16-only measurement never sizes an FP32 assignment and that missing rates remain conservative.
