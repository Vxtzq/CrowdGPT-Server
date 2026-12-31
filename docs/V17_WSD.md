# Optional v1.7 client learning rate schedule

**Install before training and leave WSD off until you decide.** The schedule is
in `src/crowdgpt_server/token_wsd.py` and ships with the package. The server
counts applied training tokens on v1.7 even while the schedule is off. v1.6
ignores WSD. There is no client upgrade specific to this feature.

## Activation for a host with only a Python editor

1. Keep the existing v1.7 model, checkpoint directory and peak LR settings.
   Start the server normally with `crowdgpt-server` or the host's restart
   control. Leave the commented WSD line alone. Check `/api/model_info` for
   `modelVersion: v1.7`, `wsd.enabled: false`, the intended `wsd.peakLr` and
   `wsd.untrackedThroughStep: 0`. After a successful pool, `wsd.appliedTokens`
   should increase.
2. With no override, v1.7 defaults to **4e-4** and v1.6 to **1e-4**.
   Check for an existing `CROWDGPT_TARGET_LR` override before upgrading.
   To keep the old peak, set `os.environ["CROWDGPT_TARGET_LR"] = "0.0001"`
   immediately **above** `CROSS_CHECK = {` in `src/crowdgpt_server/server.py`. Changing the peak
   takes effect even with WSD off. The server clears the outer momentum buffer
   on next use when the peak changes. It keeps the model weights.
   Rates above 1e-4 require local warmup and support for both settings from
   every peer. Otherwise the pool uses 1e-4.
3. When ready, preferably before 540B applied tokens, back up the run, let the
   current aggregation finish and uncomment this one line in `server.py`
   immediately above `WSD = token_wsd.Schedule.from_env(...)`.

   ```python
   os.environ["CROWDGPT_WSD"] = "1"
   ```

4. Restart gracefully. Check `/api/model_info` or `/api/stats` for
   `wsd.enabled: true`, the restored count, `wsd.phase` and `wsd.nextTargetLr`.
   Inspect a new task's `crossCheck.targetLr` and the client cohort log. Already
   assigned pools keep the LR and warmup agreed by their peers. No reset,
   checkpoint conversion, data reshuffle or model switch is needed.

For a service or Compose deployment, set `CROWDGPT_WSD=1` in the environment
instead of editing Python. Recreate the service with the updated environment.
Keep just one source of configuration. To disable, set the flag to `0` and
restart. **Disabling during decay raises new offers back to the peak.** Review
that change first. Turning it on late moves directly to the rate at the saved
token count.

## Defaults and example

| Applied tokens | Phase with WSD on | Target at a 4e-4 peak |
| --- | --- | ---: |
| 0 to 540B | Stable, local warmup still applies | 4e-4 |
| 540B | Cosine decay begins | 4e-4 |
| 570B | Decay midpoint | 2.2e-4 |
| 600B and later | Floor | 4e-5 |

Reaching the floor does **not** stop training. The rate is calculated once at
pool activation. The client still ramps up to its assigned rate over the first
10 local optimizer steps when supported. The optional global linear warmup
starts at the floor and ends at the peak. It is disabled by default to preserve
the existing start of training. WSD leaves the server's outer optimizer,
momentum, staleness weighting and codec unchanged.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `CROWDGPT_WSD` | 0 | 1 schedules new eligible pools |
| `CROWDGPT_WSD_TOTAL_TOKENS` | 600000000000 | Applied work at the end of decay |
| `CROWDGPT_WSD_DECAY_TOKENS` | 60000000000 | Last 10% of the example budget |
| `CROWDGPT_WSD_WARMUP_TOKENS` | 0 | Optional global warmup length |
| `CROWDGPT_WSD_MIN_RATIO` | 0.1 | Final LR divided by peak LR |
| `CROWDGPT_TARGET_LR` | 0.0004 (v1.7), 0.0001 (v1.6) | Client peak |
| `CROWDGPT_TARGET_WARMUP_STEPS` | 10 | Local optimizer warmup per pool |
| `CROWDGPT_WSD_PRIOR_TOKENS` | empty | Verified missing prefix only |

Use integer token counts. Decay must be positive, warmup nonnegative, their
sum at most the total, and the final ratio greater than zero and at most one.
The budget is independent of uploaded shards and the dataset size reported by HF.

The scheduled offer assumes all peers support a server-specified LR. A peak
above 1e-4 also requires a positive local warmup and support for that warmup on
every peer. Incompatible pools retain the existing 1e-4 fallback, which can
exceed the scheduled LR late in training. Check actual task values and
client versions before relying on uniform decay. The server's general
`crossCheck.targetLr` configuration continues to describe the peak.

## Counting and recovery

* Accepted cross-check peers repeat the same assignment. Their bounded
  token counts are averaged. A merged dense file is divided by its contributing
  peer count. Independent solo assignments add work separately. Rejected and
  zero-weight updates contribute nothing. A norm revert does not advance the count.
* This is training work measured from reported tokens capped by the task budget.
  It cannot identify duplicated text across different assignments or epochs.
  The public GPU-token total can count matching peers twice.
* Keep `wsd_latest.json`, `model_latest.bin` and `engram_latest.bin` together.
  Preserve timestamps during backup. The marker checks sizes and modification
  times. It tracks the persisted weights even if `global_state.json` has moved
  ahead. A mismatch needs investigation before re-enabling WSD. Numbered
  checkpoints carry `wsdProgress` in `model_step_N.json`. HF exports carry it in
  `training_state.json` with the same step as the exported weights.
* If the first patched startup resumes step N without history,
  `wsd.untrackedThroughStep` is N. Tracking continues with WSD off, and enabling
  with unknown history fails. Reconstruct the **applied work through N only**
  from trusted per-pool records. Never substitute fleet throughput or a guess
  based on step count. If the count is unavailable, keep WSD off.
* With that verified prefix, set `CROWDGPT_WSD_PRIOR_TOKENS` for one restart
  with WSD off. A file-only host can set it with `os.environ` above the WSD
  declaration. Confirm the full count and `untrackedThroughStep: 0`. Let a
  checkpoint persist, remove the override, then confirm the next restart restores
  the full count. A checkpoint with complete history ignores this override.

## Verification

Run the following from the server checkout with the test dependencies installed.

```sh
python -m pytest -q tests/test_token_wsd.py tests/test_aggregation_v2.py tests/test_round_restore.py tests/test_reload_checkpoint.py
```

For a private smoke test use a disposable run, local clients and a short budget.
For example, with 196,608 applied tokens per pool, set total and decay to
393,216 each. Start with WSD off, enable after the first pool, restart after
the second and check a third assignment. At a 4e-4 peak expect the three
offers in order to be 4e-4, 2.2e-4 and 4e-5. Check both peers, accepted
updates, the saved count and the next offer after each restart.

This checks the mechanism. To evaluate training quality, branch from one
immutable checkpoint, keep data order, optimizer, density, hardware mix and
applied work matched, and compare constant LR against decay using the same
held-out next-token loss on saved weights. Compare live and EMA separately.
