#!/usr/bin/env python3
"""Compare a published Crowd-v1.6 checkpoint and its EMA on fixed windows, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open


CLIENT_REF = "ac75286a28b3a07a7cb47ca4684335416e8740b5"
MANIFEST = "be70f2cb3c7c597cd00cf0c58646e47f46059fb93660ae38e64c77c7de85bfcc"
ROLES = {
    "raw": ("model_bf16.safetensors", "engram_bf16.safetensors"),
    "ema": ("model_ema_bf16.safetensors", "engram_ema_bf16.safetensors"),
}


def verify_snapshot(folder: Path, revision: str):
    """Check the saved Hub tree first. A revision can inherit an older EMA pair."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("provide a full, immutable Hub commit ID")
    tree = json.loads((folder / "tree.json").read_bytes())
    files = {entry["path"]: entry for entry in tree}
    names = [name for pair in ROLES.values() for name in pair]
    for name in [*names, "training_state.json"]:
        if files.get(name, {}).get("lastCommit", {}).get("id") != revision:
            raise ValueError(f"{name}: missing or last updated in a different commit")

    data = (folder / "training_state.json").read_bytes()
    blob = b"blob %d\0" % len(data) + data
    if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != files["training_state.json"]["oid"]:
        raise ValueError("training_state.json does not match its Git blob ID")
    state = json.loads(data)
    if (state["modelVersion"] != "v1.6" or state["architecture"] != "SotaGPT"
            or any(type(state[k]) is not int or state[k] < 1
                   for k in ("weightEmaUpdates", "globalStep"))):
        raise ValueError("expected a Crowd-v1.6 snapshot with EMA updates")

    digests = {}
    for name in names:
        entry = files[name]
        path = folder / name
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"{name}: incorrect byte count")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != entry["lfs"]["oid"]:
            raise ValueError(f"{name}: SHA-256 mismatch")
        digests[name] = digest
    return state, digests


def verify_client(root: Path):
    """Require the same checkout that supplies the model, sampler and evaluation set."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if (not (root / "crowdgpt/client/model/transformer.py").is_file()
            or git("rev-parse", "HEAD") != CLIENT_REF
            or git("status", "--porcelain", "--", "crowdgpt", "eval/ng-eval-v1")):
        raise ValueError(f"use a clean CrowdGPT checkout at {CLIENT_REF}")


def samples(root: Path, evaluation, count: int, seed: int):
    manifest = evaluation.load_manifest(root / "eval/ng-eval-v1/manifest.json",
                                        expected_sha256=MANIFEST)
    paths = evaluation.verify_shards(manifest, root=root)
    windows = evaluation.sample_windows(manifest, count, seed=seed)
    ordered = sorted((w.shard, w.offset) for w in windows)
    for (i, a), (j, b) in zip(ordered, ordered[1:]):
        if i == j and b - a < manifest.seq_len:
            raise ValueError("overlapping target windows, reduce --windows or change --seed")
    sequences = []
    for w in windows:
        seq = evaluation.read_window(paths[w.shard], w.offset, manifest.seq_len + 1,
                                     manifest.shards[w.shard].dtype)
        if seq.min() < 0 or seq.max() >= manifest.vocab_size:
            raise ValueError("token outside the manifest vocabulary")
        sequences.append(seq)
    return manifest, windows, sequences


def load_client(root: Path):
    """Use the client model directly, without launching the GUI, updater or trainer."""
    sys.path.insert(0, str(root))
    from crowdgpt.client.core import config, launcher
    from crowdgpt.ng import eval as evaluation

    # The client's storage module needs these at import. Doctor mode skips mkdir.
    launcher.bind({"CLIENT_FILE": root / "client.py", "_DOCTOR_ONLY": True})
    from crowdgpt.client.model.transformer import SotaGPT

    if not config.ENGRAM_ACTIVE:
        raise ValueError("Engram must be enabled for both candidates")
    return config, SotaGPT, evaluation


def flat(path: Path, size: int):
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.keys() != ["weights"]:
            raise ValueError(f"{path.name}: expected one tensor named weights")
        tensor = f.get_tensor("weights")
    if tensor.shape != (size,) or tensor.dtype != torch.bfloat16:
        raise ValueError(f"{path.name}: expected {size} flat BF16 weights")
    return tensor


@torch.inference_mode()
def window_loss(model, sequence, chunk=128):
    """Mean next-token NLL. Keep only a slice of the full vocabulary logits in memory."""
    ids = torch.as_tensor(sequence, dtype=torch.long, device="cpu")
    hidden = model.forward_features(ids[:-1].unsqueeze(0), use_ckpt=False)[0]
    targets = ids[1:]
    total = 0.0
    for start in range(0, len(targets), chunk):
        logits = model.lm_head(hidden[start:start + chunk])
        losses = F.cross_entropy(logits.double(), targets[start:start + chunk], reduction="sum")
        total += losses.item()
    if not math.isfinite(total):
        raise ValueError("non-finite loss")
    return total / len(targets)


@torch.inference_mode()
def score(model, config, folder: Path, role: str, sequences):
    weights, engram = ROLES[role]
    model.load_base_weights(flat(folder / weights, config.EXPECTED_MODEL_SIZE))
    table = model.engram.table.weight
    table.copy_(flat(folder / engram, config.EXPECTED_ENGRAM_SIZE).view_as(table))
    losses = []
    for i, sequence in enumerate(sequences, start=1):
        losses.append(window_loss(model, sequence))
        print(f"{role} {i}/{len(sequences)}: {losses[-1]:.8f}", file=sys.stderr, flush=True)
    return losses


def summarize(raw, ema, bootstrap, seed):
    """Resample *pairs* by taking each window's difference before bootstrapping."""
    if len(raw) != len(ema) or len(raw) < 2:
        raise ValueError("need at least two matched window pairs")
    if not all(math.isfinite(v) and v >= 0 for v in [*raw, *ema]):
        raise ValueError("invalid window loss")
    deltas = [b - a for a, b in zip(raw, ema)]
    delta = math.fsum(deltas) / len(deltas)
    low, high = bootstrap(deltas, seed=seed, iterations=10000)
    return {
        "rawLoss": math.fsum(raw) / len(raw),
        "emaLoss": math.fsum(ema) / len(ema),
        "emaMinusRaw": delta,
        "pairedBootstrap95": [low, high],
        "emaLowerWindows": sum(d < 0 for d in deltas),
        "perplexityChangePercent": 100 * math.expm1(delta),
    }


def compare(root: Path, folder: Path, revision: str, count: int, seed: int):
    verify_client(root)
    state, digests = verify_snapshot(folder, revision)
    config, model_class, evaluation = load_client(root)
    expected = {**config.MODEL_CONFIG, "engramBuckets": config.ENG_NUM_BUCKETS,
                "engramDim": config.DIM, "modelSize": config.EXPECTED_MODEL_SIZE,
                "engramParams": config.EXPECTED_ENGRAM_SIZE}
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError("checkpoint layout differs from client")
    manifest, windows, sequences = samples(root, evaluation, count, seed)
    if (manifest.tokenizer != config.TOKENIZER_REPO or manifest.vocab_size > config.VOCAB_SIZE
            or manifest.seq_len > config.MAX_SEQ_LEN):
        raise ValueError("incompatible evaluation manifest")

    model = model_class("CPU", torch.device("cpu"), gpu_layers=0, bs=1,
                        sl=manifest.seq_len, u8_override=False).eval()
    raw = score(model, config, folder, "raw", sequences)
    ema = score(model, config, folder, "ema", sequences)
    return {
        "revision": revision, "step": state["globalStep"], "sha256": digests,
        "clientRevision": CLIENT_REF, "manifestSha256": manifest.sha256(),
        "torch": torch.__version__, "cpuThreads": torch.get_num_threads(),
        "seed": seed, "windows": count, "tokensPerModel": count * manifest.seq_len,
        "lossUnit": "nats/token",
        **summarize(raw, ema, evaluation.bootstrap_ci, seed),
        "pairs": [{"shard": w.shard, "offset": w.offset, "raw": a, "ema": b}
                  for w, a, b in zip(windows, raw, ema)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="See docs/PAIRED_EMA_EVAL.md for snapshot preparation.")
    parser.add_argument("--client-root", type=Path, required=True, help="trusted CrowdGPT checkout")
    parser.add_argument("--snapshot", type=Path, required=True, help="local files and tree.json")
    parser.add_argument("--revision", required=True, help="40-character Hugging Face commit")
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.windows < 2 or args.threads < 1:
        parser.error("need at least two windows and one CPU thread")
    torch.set_num_threads(args.threads)
    try:
        result = compare(args.client_root.resolve(), args.snapshot, args.revision,
                         args.windows, args.seed)
    except (ValueError, OSError, KeyError, RuntimeError, SafetensorError,
            subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
