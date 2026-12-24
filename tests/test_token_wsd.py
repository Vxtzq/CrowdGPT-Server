"""Regression tests for the v1.7 per-pool LR, including activation after a restart."""
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from crowdgpt_server import server
from crowdgpt_server import token_wsd as wsd


B = 1_000_000_000
PEAK = 4e-4


@pytest.mark.parametrize("value", [None, "", "  "])
def test_unset_peak_uses_model_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("CROWDGPT_TARGET_LR", raising=False)
    else:
        monkeypatch.setenv("CROWDGPT_TARGET_LR", value)
    assert server._configured_target_lr("v1.7") == PEAK
    assert server._configured_target_lr("v1.6") == 1e-4


@pytest.mark.parametrize("value,expected", [
    ("0.0001", 1e-4), (" 2e-4 ", 2e-4), ("0", 1e-4), ("-1", 1e-4),
    ("1.1e-2", 1e-4), ("nan", 1e-4), ("inf", 1e-4), ("oops", 1e-4),
])
def test_explicit_peak_and_safe_fallback(monkeypatch, value, expected):
    monkeypatch.setenv("CROWDGPT_TARGET_LR", value)
    for version in ("v1.6", "v1.7"):
        assert server._configured_target_lr(version) == expected


def test_v17_default_requires_warmup_and_capable_peers(monkeypatch):
    monkeypatch.delenv("CROWDGPT_TARGET_LR", raising=False)
    caps = dict(supports_target_lr=True, supports_target_warmup=True)
    pool = {"clients": ["a", "b"]}
    with patch.multiple(server, WSD=None, client_hardware={"a": caps, "b": caps.copy()}), patch.dict(
        server.CROSS_CHECK, TARGET_LR=server._configured_target_lr("v1.7"),
        TARGET_WARMUP_STEPS=server.DEFAULT_TARGET_WARMUP_STEPS,
    ):
        assert server._pool_target_lr(pool) == PEAK
        assert server._pool_target_warmup_steps(pool) == 10
        for flag in caps:
            with patch.dict(server.client_hardware["b"], {flag: False}):
                assert server._pool_target_lr(pool) == 1e-4
        server.CROSS_CHECK["TARGET_WARMUP_STEPS"] = 0
        assert server._pool_target_lr(pool) == 1e-4


def test_defaults_and_late_cutover():
    off = wsd.Schedule.from_env({})
    on = wsd.Schedule.from_env({"CROWDGPT_WSD": "1"})
    for n in (0, 1, 540 * B, 570 * B, 600 * B, 700 * B):
        assert off.offer(n, PEAK) == ("off", PEAK)
    assert on.offer(0, PEAK) == ("stable", PEAK)
    assert on.offer(540 * B, PEAK) == ("decay", PEAK)
    assert on.offer(570 * B, PEAK)[1] == pytest.approx(2.2e-4)
    for n in (600 * B, 700 * B):
        assert on.offer(n, PEAK) == ("floor", 4e-5)
    rates = [on.offer(i * B, PEAK)[1] for i in range(601)]
    assert rates == sorted(rates, reverse=True)


def test_global_warmup_and_cosine():
    cfg = wsd.Schedule.from_env({
        "CROWDGPT_WSD": "1", "CROWDGPT_WSD_TOTAL_TOKENS": "1000",
        "CROWDGPT_WSD_WARMUP_TOKENS": "100", "CROWDGPT_WSD_DECAY_TOKENS": "200",
        "CROWDGPT_WSD_MIN_RATIO": "0.2",
    })
    assert cfg.offer(0, PEAK) == ("warmup", PEAK * .2)
    assert cfg.offer(50, PEAK)[1] == pytest.approx(PEAK * .6)
    assert cfg.offer(100, PEAK) == ("stable", PEAK)
    assert cfg.offer(850, PEAK)[1] == pytest.approx(PEAK * (.6 + .4 * math.cos(math.pi / 4)))


@pytest.mark.parametrize("name,value", [
    ("WSD", "maybe"), ("WSD_MIN_RATIO", "nan"), ("WSD_MIN_RATIO", "0"),
    ("WSD_MIN_RATIO", "1.1"), ("WSD_TOTAL_TOKENS", "600B"),
    ("WSD_WARMUP_TOKENS", "-1"), ("WSD_WARMUP_TOKENS", str(550 * B)),
    ("WSD_DECAY_TOKENS", "0"), ("WSD_DECAY_TOKENS", str(700 * B)),
])
def test_bad_options(name, value):
    with pytest.raises(ValueError):
        wsd.Schedule.from_env({"CROWDGPT_" + name: value})


def test_late_install_requires_verified_prefix_only_once():
    incomplete = wsd.Progress.restore({}, 47, False)
    assert incomplete == wsd.Progress(0, 47)
    meta = {"globalStep": 53, "wsdProgress": wsd.Progress(1200, 47).snapshot()}
    with pytest.raises(ValueError, match="through step 47"):
        wsd.Progress.restore(meta, 53, True)
    ready = wsd.Progress.restore(meta, 53, True, "34000")
    assert ready == wsd.Progress(35200)
    meta["wsdProgress"] = ready.snapshot()
    assert wsd.Progress.restore(meta, 53, True, "34000") == ready
    with pytest.raises(ValueError):
        wsd.Progress.restore(meta, 54, True)
    assert wsd.Progress.restore({}, 0, True, "34000") == wsd.Progress()


def test_restore_clock_from_weights_not_newer_global_state(tmp_path):
    paths = (tmp_path / "model_latest.bin", tmp_path / "engram_latest.bin")
    for p in paths:
        p.write_bytes(b"test")
    log = logging.getLogger(__name__)
    clock = wsd.Progress(542 * B)
    wsd.save_latest(tmp_path, paths, 30, clock)
    assert wsd.load_latest(tmp_path, paths, 35, True, log) == clock
    paths[1].write_bytes(b"replacement")
    with pytest.raises(ValueError, match="does not match"):
        wsd.load_latest(tmp_path, paths, 35, True, log)
    assert wsd.load_latest(tmp_path, paths, 35, False, log) == wsd.Progress(0, 35)


def test_only_validated_work_counts():
    def pool(name, *paths, **extras):
        return dict(pool_id=name, target_steps=10, deltas=[(p, 1.) for p in paths], **extras)
    def row(path, n, eff=1.):
        return ("id", path, 1., SimpleNamespace(tokens=n), eff, 1.)
    pools = [pool("a", "p", "q", "r"), pool("b", "s"), pool("c", "u"),
             pool("d", "m", mergedPeers=2), pool("power", "i", "j")]
    accepted = [row("p", 100), row("q", 100), row("s", 999999), row("u", 800, 0.),
                row("m", 100), row("i", 25), row("j", 80)]
    assert wsd.applied_tokens(pools, accepted, batch_size=2, seq_len=40,
                              fallback_steps=10, power_id="power") == 100 + 800 + 50 + 25 + 80


def test_pool_offer_and_legacy_safety():
    peer = dict(supports_target_lr=True, supports_target_warmup=True)
    pool = {"clients": ["p", "q"]}
    with patch.multiple(server, WSD=wsd.Schedule(True), _wsd_progress=wsd.Progress(570 * B),
                        client_hardware={"p": peer, "q": peer.copy()}), patch.dict(
            server.CROSS_CHECK, TARGET_LR=PEAK, TARGET_WARMUP_STEPS=10):
        outer = server._server_lr(123)
        assert server._pool_target_lr(pool) == pytest.approx(2.2e-4)
        assert server._pool_target_warmup_steps(pool) == 10
        assert server._wsd_status()["wsd"]["phase"] == "decay"
        server._wsd_progress = wsd.Progress(600 * B)
        assert server._pool_target_lr(pool) == pytest.approx(4e-5)
        assert server._server_lr(123) == outer
        server.client_hardware["p"]["supports_target_warmup"] = False
        assert server._pool_target_lr(pool) == server.LEGACY_CLIENT_LR
        server.client_hardware["p"]["supports_target_lr"] = False
        assert server._pool_target_lr(pool) == server.LEGACY_CLIENT_LR
        server.WSD = None
        assert server._wsd_status() == {}


def test_explicit_legacy_peak_can_decay_below_legacy():
    with patch.multiple(server, WSD=wsd.Schedule(True), _wsd_progress=wsd.Progress(600 * B),
                        client_hardware={"p": {"supports_target_lr": True}}), patch.dict(
            server.CROSS_CHECK, TARGET_LR=1e-4):
        assert server._pool_target_lr({"clients": ["p"]}) == pytest.approx(1e-5)


def test_payload_for_late_peer_keeps_activated_rate():
    pool = dict(pool_id="pair", clients=["a", "b"], task_id="test", target_seed=42,
                chunk_idx=0, target_warmup_steps=10)
    caps = dict(supports_target_lr=True, supports_target_warmup=True)
    with patch.multiple(server, WSD=wsd.Schedule(True), _wsd_progress=wsd.Progress(570 * B),
                        db={"tasks": {}}, ORCH=None, client_hardware={"a": caps, "b": caps},
                        _build_hf_weights_metadata=lambda *a, **k: None,
                        _pool_deadline=lambda pool, now: now + 10, _ticket_info=lambda *a: None), \
            patch.dict(server.CROSS_CHECK, TARGET_LR=PEAK, TARGET_WARMUP_STEPS=10):
        pool["target_lr"] = server._pool_target_lr(pool)
        first = server._build_task_payload(pool, "a")["crossCheck"]
        server._wsd_progress = wsd.Progress(600 * B)
        second = server._build_task_payload(pool, "b")["crossCheck"]
        assert first["targetLr"] == second["targetLr"] == pytest.approx(2.2e-4)
        assert first["targetWarmupSteps"] == second["targetWarmupSteps"] == 10
        assert server._pool_target_lr(pool) == pytest.approx(4e-5)


def test_server_flushes_latest_and_numbered_progress(tmp_path, monkeypatch):
    monkeypatch.delenv("CROWDGPT_WSD_PRIOR_TOKENS", raising=False)
    clock = wsd.Progress(570 * B)
    with patch.multiple(server, WSD=wsd.Schedule(False), _wsd_progress=clock,
                        global_step=50, MODEL_SIZE=8, ENG_PARAMS=4, _LAST_SAVED_STEP=None,
                        global_weights=torch.arange(8), global_engram_weights=torch.arange(4),
                        CHECKPOINT_DIR=tmp_path, GLOBAL_STATE_FILE=tmp_path / "global_state.json",
                        LATEST_CHECKPOINT_FILE=tmp_path / "model_latest.bin",
                        ENGRAM_CHECKPOINT_FILE=tmp_path / "engram_latest.bin"):
        server.handle_checkpoints()
        info = json.loads((tmp_path / "model_step_50.json").read_text())
        assert wsd.Progress.restore(info, 50, True) == clock
        server.WSD = wsd.Schedule(True)
        server._wsd_progress = wsd.Progress()
        server._load_wsd_checkpoint()
        assert server._wsd_progress == clock
        server.global_step = 51
        server._wsd_progress = wsd.Progress(571 * B)
        server.save_latest_checkpoint()
        server._wsd_progress = wsd.Progress()
        server.global_step = 53
        server._load_wsd_checkpoint()
        assert server._wsd_progress == wsd.Progress(571 * B)
        assert server._LAST_SAVED_STEP == 51


def test_hf_export_pins_progress_to_weight_step(tmp_path, monkeypatch):
    class ApplyLock:
        def __enter__(self):
            pass

        def __exit__(self, *exc):
            # Another pool finishes before the upload thread serializes its JSON.
            server.global_step += 1
            server._wsd_progress = wsd.Progress(571 * B)

    captured = {}

    def fake_upload(*, folder_path, **kwargs):
        captured.update(json.loads((Path(folder_path) / "training_state.json").read_text()))

    api = SimpleNamespace(upload_folder=fake_upload)
    monkeypatch.setattr(server, "HfApi", lambda **kw: api, raising=False)
    with patch.multiple(server, WSD=wsd.Schedule(True), _wsd_progress=wsd.Progress(570 * B),
                        global_step=50, global_weights=torch.zeros(8), global_engram_weights=None,
                        CHECKPOINT_DIR=tmp_path, DATA_DIR=tmp_path, HF_ENABLED=True, HF_TOKEN="",
                        HF_FP32_UPLOAD_HOURS=-1, weight_ema_decay=lambda: 0,
                        _apply_lock=ApplyLock(), _save_flat_safetensors_torch=lambda *a: None,
                        _drop_page_cache=lambda *a, **k: None, last_hf_upload_time=0,
                        _extract_commit_sha=lambda _: "test", _set_hf_revision=lambda *a: True,
                        PUB=SimpleNamespace(event=lambda *a, **k: None)):
        assert server.upload_to_huggingface(retries=1)
        assert server.global_step == 51
        assert wsd.Progress.restore(captured, 50, True) == wsd.Progress(570 * B)


@pytest.mark.parametrize("step", [-1, 50])
def test_reload_without_history_fails_before_weight_swap(tmp_path, monkeypatch, step):
    monkeypatch.delenv("CROWDGPT_WSD_PRIOR_TOKENS", raising=False)
    state = tmp_path / "global_state.json"
    state.write_text('{"globalStep": 50}')
    (tmp_path / "model_step_50.bin").write_bytes(bytes(32))
    with patch.multiple(server, WSD=wsd.Schedule(True), _wsd_progress=wsd.Progress(570 * B),
                        global_step=51, GLOBAL_STATE_FILE=state, CHECKPOINT_DIR=tmp_path,
                        MODEL_SIZE=8, _admin_ok=lambda _: True, _admin_secret=lambda *a: "",
                        round_state={}), patch.object(server, "load_model_weights") as reload_base:
        with pytest.raises(server.HTTPException) as exc:
            server.reload_checkpoint(step=step)
        assert exc.value.status_code == 409
        assert server.global_step == 51 and server._wsd_progress == wsd.Progress(570 * B)
        reload_base.assert_not_called()


@pytest.mark.parametrize("step", [-2, 1.5, True, "50"])
def test_reload_requires_integer_step_or_latest(step):
    with patch.multiple(server, _admin_ok=lambda _: True, _admin_secret=lambda *a: ""):
        with pytest.raises(server.HTTPException) as exc:
            server.reload_checkpoint(step=step)
        assert exc.value.status_code == 400


@pytest.mark.parametrize("name", ["model_step_50.json", "model_step_50.bin", "engram_step_50.bin"])
def test_reload_rejects_linked_artifacts_before_weight_swap(tmp_path, name):
    target = tmp_path / "other"
    target.write_bytes(bytes(32))
    try:
        (tmp_path / name).symlink_to(target)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this filesystem: {exc}")
    if name != "model_step_50.bin":
        (tmp_path / "model_step_50.bin").write_bytes(bytes(32))
    weights = torch.zeros(8)
    with patch.multiple(server, WSD=wsd.Schedule(), _wsd_progress=wsd.Progress(570 * B),
                        global_step=51, CHECKPOINT_DIR=tmp_path, global_weights=weights,
                        MODEL_SIZE=8, _admin_ok=lambda _: True, _admin_secret=lambda *a: "",
                        round_state={}):
        with pytest.raises(server.HTTPException) as exc:
            server.reload_checkpoint(step=50)
        assert exc.value.status_code == 409 and exc.value.detail == "Invalid checkpoint file"
        assert server.global_weights is weights and server.global_step == 51
        assert server._wsd_progress == wsd.Progress(570 * B)
