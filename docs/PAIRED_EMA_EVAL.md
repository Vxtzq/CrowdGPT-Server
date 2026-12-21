# Comparing the published Crowd-v1.6 model with its moving average

Use [compare_ema.py](../tools/compare_ema.py) to answer one question. At the same
publication step, which set of weights gives the next token more probability on a
fixed sample? Run this on a separate CPU machine after publication. No volunteer
client needs to connect and the coordinator never waits for evaluation.

The raw model contains the current weights. The exponential moving average (EMA)
smooths recent weight changes but can lag behind a rapidly improving model.
Either can win. The tool evaluates both, including their respective Engram
tables, and reports a paired difference. It never selects weights for training
or changes credits, matchmaking, downloads, the aggregation gate or server APIs.

## Result at step 13,575

**No clear winner.** On the [common export](https://huggingface.co/Vxtzq/Crowd-v1.6/tree/876f942754749361045eaf12be8009e2171bb324),
each model scored lower on eight of the 16 passages. The 95% interval for
the mean difference includes zero. This sample gives no reason to switch the
published default. The [full JSON report](ema-step-13575.json) includes all
window positions, losses and weight digests.

| Measure | Regular | EMA |
| --- | ---: | ---: |
| Mean loss, nats per token | 4.434645 | 4.435091 |
| Perplexity | 84.3222 | 84.3598 |
| Next-token targets | 32,768 | 32,768 |

EMA minus regular was +0.000446 nats/token, with a paired 95% bootstrap
interval of [−0.003693, +0.004651]. Perplexity changed by +0.0446%.

The run used Python 3.11.15, PyTorch 2.6.0, NumPy 2.4.6 and safetensors
0.8.0 on Windows. Four CPU threads took 710 seconds including model loading
and verification, excluding downloads. Peak process working set was 6.26 GiB.
As a separate accuracy check, on the first 129 targets of the first passage
for both models, the chunked calculation agreed with full client logits and
the client's NumPy loss within 0.0000001 nats/token. Small floating-point
differences across builds and hardware are expected.

## Why check the upload first?

The server can publish raw and averaged files on different schedules. A commit
can **contain** all four files even if only the two raw files changed.
For example, in [this revision](https://huggingface.co/Vxtzq/Crowd-v1.6/tree/59e3615104840babf81cbf7d4a303cab58465d17)
the raw files came from step 13,778 while both EMA files came from 13,575.
Comparing them would mix the effects of averaging and 203 more training steps.

Use an upload where the expanded Hub tree lists the requested commit as
`lastCommit.id` for the four files and `training_state.json`. The tool checks
that condition before reading any large file. It also checks the metadata's Git
blob ID, the file sizes and LFS SHA-256 digests, client layout, BF16 type, tensor
name and element count. This conservative rule can skip an unchanged file.
It establishes a shared **export** step. The EMA's most recent internal update
may still lag that export. Keep the inputs read-only during a run and obtain
the tree from the trusted Hub endpoint.

## Reproduce the check

Use Python 3.11, Git and an isolated environment with the server dependencies.
The example below uses a separate directory outside the server checkout.
Allow about 4.1 GB of downloads for the four weights and headroom for the
checkout, Python environment and report. Use a trusted client checkout because
the tool imports Python code from it. It never imports code from the model repo.

From the root of CrowdGPT-Server, in Bash, prepare the fixed client and data.

```bash
set -eu
work=$(mktemp -d)
client="$work/client"
snapshot="$work/snapshot"
mkdir "$snapshot"
ref=ac75286a28b3a07a7cb47ca4684335416e8740b5
git init -q "$client"
git -C "$client" fetch --depth=1 https://github.com/Vxtzq/CrowdGPT.git "$ref"
git -C "$client" checkout --detach FETCH_HEAD

rev=876f942754749361045eaf12be8009e2171bb324
repo=Vxtzq/Crowd-v1.6
curl -fsSL "https://huggingface.co/api/models/$repo/tree/$rev?expand=true" \
  -o "$snapshot/tree.json"
for file in training_state.json model_bf16.safetensors engram_bf16.safetensors \
            model_ema_bf16.safetensors engram_ema_bf16.safetensors
do
  curl -fsSL --retry 3 "https://huggingface.co/$repo/resolve/$rev/$file" \
    -o "$snapshot/$file"
done
```

Run offline in the same shell. A CPU build of PyTorch is sufficient.
The tool uses two CPU threads by default. The example uses four.

```bash
CROWDGPT_ENGRAM=1 python tools/compare_ema.py \
  --client-root "$client" --snapshot "$snapshot" --revision "$rev" \
  --windows 16 --seed 0 --threads 4 > "$work/report.json"
cat "$work/report.json"
```

Progress goes to stderr. Only a successful exit produces a complete JSON report.
For a new comparison, use a new snapshot directory and a full commit ID.
If any file is stale or missing, wait for a common export. Never fill a gap
with the other model's Engram table. The trial is independent of the
`CROWDGPT_EVAL_URL` sidecar and does not write `heldoutLoss`.

## How scoring works

1. Verify the pinned client revision and the canonical manifest digest for
   [ng-eval-v1](https://github.com/Vxtzq/CrowdGPT/blob/ac75286a28b3a07a7cb47ca4684335416e8740b5/docs/NG_EVAL_SET.md).
   Verify every data shard, then sample once using the client's deterministic
   sampler. Both runs reuse the same sequences in the same order. A window of
   2,049 token IDs contributes 2,048 next-token targets. The manifest stride
   allows overlap, so the tool rejects samples with shared target positions.
2. Load the client's SotaGPT on CPU in evaluation mode. Copy BF16 weights
   into FP32 parameters. Score the raw pair, then replace **both** weight
   vectors in the same model for EMA. No optimizer, gradients or second model
   are needed. The language head projects 128 positions at a time, with FP64
   cross-entropy over the entire vocabulary. The manifest's token range
   (151,643) fits the model's 151,669 logits. No output classes are dropped.
3. Average next-token negative log likelihood in nats within each window.
   All windows have the same length. Compute EMA minus raw on each one, then
   resample those paired differences 10,000 times using the client's seeded
   percentile bootstrap. The report includes offsets, both losses and the
   95% interval. Perplexity changes by `100 * expm1(mean difference)` percent.
4. A negative difference favors EMA. A positive difference favors raw.
   An interval crossing zero leaves the direction uncertain. This interval
   describes variation across sampled windows, under an independence
   assumption. Documents can be related even without overlapping tokens.
   It does not measure variation across training runs or checkpoints.

## Using the results

The data came from a pending review queue. Some material could have entered
training later. Treat this set as a fixed comparison, and confirm any proposed
switch on separately reserved text and several fresh exports. Keep the seed,
window count, client revision, data and numerical settings fixed across runs.
The dashboard reports losses during local training on other batches. The two
absolute loss levels cannot be compared directly.

This is an offline complement to [issue #67](https://github.com/Vxtzq/CrowdGPT-Server/issues/67).
For an operator trial, score only complete exports on a separate machine.
Archive the JSON by revision and use the raw series to track the training
checkpoint. Keep EMA in its own series. Record a missed evaluation as missing.
If a later experiment changes the learning rate, start both runs from the
same state and match the training data, order and verified token counts.
Compare both validation loss per token budget and progress per hour.

## Tests without a model download

```bash
python -m pytest -q tests/test_compare_ema.py
```

The tests use tiny local tensors and a controlled next-token example. They
exercise role selection, stale or corrupted inputs, target shifting, the
last short projection chunk, nonfinite losses, paired differences and ties.
