"""Offline CPU tests. No Hub access, client installation or large weights required."""

import hashlib
import json
import math
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tools import compare_ema as tool


REV = "b" * 40


@pytest.fixture
def snapshot(tmp_path):
    state = {"modelVersion": "v1.6", "architecture": "SotaGPT", "globalStep": 99,
             "weightEmaUpdates": 8, "modelSize": 9, "engramParams": 9,
             "engramBuckets": 3, "engramDim": 3}
    data = json.dumps(state).encode()
    (tmp_path / "training_state.json").write_bytes(data)
    oid = hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
    tree = [{"path": "training_state.json", "lastCommit": {"id": REV}, "oid": oid}]
    for role, names in tool.ROLES.items():
        for name in names:
            # Only the EMA has both an identity output matrix and nonzero feature vectors.
            weights = (torch.eye(3) if role == "ema" else torch.zeros(3, 3))
            path = tmp_path / name
            save_file({"weights": weights.flatten().bfloat16()}, str(path))
            tree.append({"path": name, "size": path.stat().st_size, "lastCommit": {"id": REV},
                         "lfs": {"oid": hashlib.sha256(path.read_bytes()).hexdigest()}})
    (tmp_path / "tree.json").write_text(json.dumps(tree))
    return tmp_path


class Tiny(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.engram = SimpleNamespace(table=torch.nn.Embedding(3, 3))
        self.lm_head = torch.nn.Linear(3, 3, bias=False)

    def load_base_weights(self, weights):
        self.lm_head.weight.copy_(weights.view(3, 3))

    def forward_features(self, ids, use_ckpt):
        assert ids.device.type == "cpu" and not use_ckpt and not torch.is_grad_enabled()
        return self.engram.table(ids)


def test_end_to_end_uses_both_ema_files_and_identical_windows(snapshot, monkeypatch):
    config = SimpleNamespace(MODEL_CONFIG={}, ENG_NUM_BUCKETS=3, DIM=3, EXPECTED_MODEL_SIZE=9,
                             EXPECTED_ENGRAM_SIZE=9, TOKENIZER_REPO="test", VOCAB_SIZE=3,
                             MAX_SEQ_LEN=3)
    manifest = SimpleNamespace(tokenizer="test", vocab_size=3, seq_len=3,
                               sha256=lambda: tool.MANIFEST)
    windows = [SimpleNamespace(shard=0, offset=i) for i in (0, 4)]
    sequences = [[0, 0, 0, 0], [1, 1, 1, 1]]
    evaluation = SimpleNamespace(bootstrap_ci=lambda xs, **kw: (min(xs), max(xs)))
    monkeypatch.setattr(tool, "verify_client", lambda root: None)
    monkeypatch.setattr(tool, "load_client", lambda root: (config, Tiny, evaluation))
    monkeypatch.setattr(tool, "samples", lambda *args: (manifest, windows, sequences))
    result = tool.compare(snapshot, snapshot, REV, 2, 0)
    assert result["tokensPerModel"] == 6 and result["step"] == 99
    assert len(result["sha256"]) == 4
    assert result["rawLoss"] == pytest.approx(math.log(3))
    assert result["emaLoss"] == pytest.approx(math.log(math.e + 2) - 1)
    assert result["emaLowerWindows"] == 2 and result["emaMinusRaw"] < 0
    assert [p["offset"] for p in result["pairs"]] == [0, 4]
    json.dumps(result, allow_nan=False)


def test_reject_stale_ema_even_if_files_match_tree(snapshot):
    path = snapshot / "tree.json"
    tree = json.loads(path.read_bytes())
    tree[-1]["lastCommit"]["id"] = "c" * 40
    path.write_text(json.dumps(tree))
    with pytest.raises(ValueError, match="different commit"):
        tool.verify_snapshot(snapshot, REV)


@pytest.mark.parametrize("name,problem", [
    ("model_bf16.safetensors", "SHA-256"),
    ("engram_ema_bf16.safetensors", "SHA-256"),
    ("training_state.json", "blob ID"),
])
def test_corruption(snapshot, name, problem):
    path = snapshot / name
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match=problem):
        tool.verify_snapshot(snapshot, REV)


def test_refuse_mutable_revision_and_incomplete_download(snapshot):
    with pytest.raises(ValueError, match="immutable"):
        tool.verify_snapshot(snapshot, "main")
    path = snapshot / "model_ema_bf16.safetensors"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="byte count"):
        tool.verify_snapshot(snapshot, REV)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        tool.verify_snapshot(snapshot, REV)


@pytest.mark.parametrize("key,weights", [
    ("extra", torch.zeros(9).bfloat16()), ("weights", torch.zeros(9)),
    ("weights", torch.zeros(3, 3).bfloat16()), ("weights", torch.zeros(8).bfloat16()),
])
def test_bad_tensor_layout(tmp_path, key, weights):
    path = tmp_path / "bad.safetensors"
    save_file({key: weights}, str(path))
    with pytest.raises(ValueError):
        tool.flat(path, 9)


def test_shifted_targets_and_short_final_chunk_match_full_logits():
    model = Tiny()
    ids = torch.tensor([2, 1, 2, 0, 1, 1])
    with torch.inference_mode():
        model.engram.table.weight.copy_(torch.eye(3))
        model.lm_head.weight.copy_(2 * torch.eye(3))
        logits = model.lm_head(model.engram.table(ids[:-1])).double()
        expected = torch.nn.functional.cross_entropy(logits, ids[1:]).item()
    assert tool.window_loss(model, ids, chunk=2) == pytest.approx(expected, abs=1e-12)


def test_nonfinite_model_output_fails():
    model = Tiny()
    with torch.no_grad():
        model.lm_head.weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        tool.window_loss(model, [0, 2, 1])


def test_paired_bootstrap_and_perplexity():
    def bootstrap(values, *, seed, iterations):
        assert values == [-0.25, -0.25, -0.25]
        assert seed == 4 and iterations == 10000
        return -0.25, -0.25

    result = tool.summarize([2, 4, 6], [1.75, 3.75, 5.75], bootstrap, 4)
    assert result["pairedBootstrap95"] == [-0.25, -0.25]
    assert result["perplexityChangePercent"] == pytest.approx(-22.11992169)


def test_ties_and_regressions_keep_their_sign():
    result = tool.summarize([1, 2], [1, 2.5], lambda xs, **kw: (min(xs), max(xs)), 0)
    assert result["emaMinusRaw"] == 0.25
    assert result["perplexityChangePercent"] > 0
    assert result["emaLowerWindows"] == 0


@pytest.mark.parametrize("values", [[0.5], [float("inf"), 2], [1, -1], [1, 2, 3]])
def test_invalid_or_unpaired_losses(values):
    with pytest.raises(ValueError):
        tool.summarize([1, 2], values, None, 0)


def test_refuse_overlapping_target_windows_before_scoring(tmp_path):
    windows = [SimpleNamespace(shard=0, offset=i) for i in (1024, 0)]
    evaluation = SimpleNamespace(
        load_manifest=lambda *a, **kw: SimpleNamespace(seq_len=2048),
        verify_shards=lambda *a, **kw: [],
        sample_windows=lambda *a, **kw: windows,
    )
    with pytest.raises(ValueError, match="overlapping"):
        tool.samples(tmp_path, evaluation, 2, 0)
