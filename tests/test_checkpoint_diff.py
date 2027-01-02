"""Exercise the HF publisher and task metadata without contacting the Hub."""
import hashlib
import json
import random
import struct
from types import SimpleNamespace
from unittest.mock import Mock, patch
import zlib

import pytest

from crowdgpt_server import checkpoint_diff as cp, server


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root, step):
    folder = root / str(step)
    folder.mkdir()
    info = {}
    for i, role in enumerate(cp.ROLES):
        data = bytes([step + i]) * (cp.BLOCK + 13)
        (folder / cp.full(role)).write_bytes(data)
        info[cp.full(role)] = dict(size=len(data), sha256=sha(data))
    (folder / "training_state.json").write_text(json.dumps({"globalStep": step}))
    return folder, info


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(cp.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    return snapshot(tmp_path, 1)


def seeded(base, mode="periodic"):
    publisher = cp.Publisher(mode)
    publisher.remember(base[0], "a" * 40, 1, base[1], None)
    return publisher


@pytest.mark.parametrize("version,hf,setting,expected", [
    ("v1.7", True, None, "paired"),
    ("v1.7", True, "", "paired"),
    ("v1.7", True, "off", "off"),
    ("v1.7", True, "paired", "paired"),
    ("v1.7", True, "periodic", "periodic"),
    ("v1.7", True, "invalid", "off"),
    ("v1.6", True, None, "off"),
    ("v1.6", True, "paired", "off"),
    ("v1.6", True, "periodic", "off"),
    ("v1.7", False, None, "off"),
    ("v1.7", False, "paired", "off"),
    ("v1.7", False, "periodic", "off"),
])
def test_publisher_configuration(monkeypatch, version, hf, setting, expected):
    if setting is None:
        monkeypatch.delenv("CROWDGPT_HF_PATCH_MODE", raising=False)
    else:
        monkeypatch.setenv("CROWDGPT_HF_PATCH_MODE", setting)
    publisher = cp.Publisher.from_env(version, hf)
    assert publisher.mode == expected
    assert publisher.min_client_version == ("4.56" if expected == "periodic" else "")


def test_paired_default_has_no_version_floor_for_browser_or_older_clients(tmp_path, monkeypatch):
    monkeypatch.delenv("CROWDGPT_HF_PATCH_MODE", raising=False)
    monkeypatch.delenv("CROWDGPT_MIN_CLIENT_VERSION", raising=False)
    monkeypatch.setattr(server, "_HF_DIFF", cp.Publisher.from_env("v1.7", True))
    monkeypatch.setattr(server, "MIN_CLIENT_VERSION_FILE", tmp_path / "min_client_version.json")
    monkeypatch.setattr(server, "_min_client_version", server._load_min_client_version())
    assert server._HF_DIFF.mode == "paired"
    assert server._load_min_client_version() == ""
    assert server._version_gate(SimpleNamespace(headers={"X-Client-Version": "4.55"})) is None


@pytest.fixture
def periodic(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWDGPT_HF_PATCH_MODE", "periodic")
    monkeypatch.delenv("CROWDGPT_MIN_CLIENT_VERSION", raising=False)
    monkeypatch.setattr(server, "_HF_DIFF", cp.Publisher.from_env("v1.7", True))
    monkeypatch.setattr(server, "MIN_CLIENT_VERSION_FILE", tmp_path / "min_client_version.json")
    monkeypatch.setattr(server, "_min_client_version", server._load_min_client_version())


@pytest.mark.parametrize("version", [None, "invalid", "4.55"])
def test_periodic_requires_version_even_with_codec(periodic, monkeypatch, version):
    headers = {"X-Client-Checkpoint-Diff": cp.CODEC, "X-Client-SPK3": server.spk3.TAG}
    if version is not None:
        headers["X-Client-Version"] = version
    request = SimpleNamespace(headers=headers)
    monkeypatch.setitem(server.round_state, "is_aggregating", False)
    with patch.object(server, "_banned_reason", return_value=None), patch.object(server, "_matchmake") as match:
        response = server.get_task(request, skip_weights=True)
        assert response.status_code == 426
        assert json.loads(response.body)["minVersion"] == "4.56"
        match.assert_not_called()


def test_periodic_allows_current_versions(periodic):
    for version in ("4.56", "4.57"):
        assert server._version_gate(SimpleNamespace(headers={"X-Client-Version": version})) is None


def test_admin_cannot_clear_periodic_floor_or_stricter_env(periodic, monkeypatch):
    with patch.object(server, "_admin_ok", return_value=True), patch.object(server.PUB, "event"):
        for requested, expected in (("4.60", "4.60"), ("4.55", "4.56"), ("", "4.56")):
            result = server.admin_force_update(min_version=requested, end_round=False)
            assert result["minClientVersion"] == server._load_min_client_version() == expected
            assert json.loads(server.MIN_CLIENT_VERSION_FILE.read_text())["min"] == requested
        monkeypatch.setenv("CROWDGPT_MIN_CLIENT_VERSION", "4.58")
        assert server.admin_force_update(min_version="", end_round=False)["minClientVersion"] == "4.58"
        assert server._load_min_client_version() == "4.58"
    monkeypatch.delenv("CROWDGPT_MIN_CLIENT_VERSION")
    monkeypatch.setattr(server, "_HF_DIFF", cp.Publisher("off"))
    assert server._load_min_client_version() == ""


def test_default_and_cold_start_publish_full(base):
    folder, _ = base
    api = Mock()
    assert cp.Publisher("unknown").prepare(folder, 1, True) is None
    assert not (folder / cp.MANIFEST).exists()
    assert cp.Publisher("periodic").prepare(folder, 1, True) is None
    assert json.loads((folder / cp.MANIFEST).read_text()) == {}
    cp.publish(api, SimpleNamespace, "a/b", folder, "full", None)
    api.upload_folder.assert_called_once()
    api.create_commit.assert_not_called()


@pytest.mark.parametrize("mode", ["paired", "periodic"])
def test_atomic_publish_verify_and_pin(tmp_path, base, mode):
    folder, target = snapshot(tmp_path, 2)
    pub = seeded(base, mode)
    meta = pub.prepare(folder, 2, True)
    only = mode == "periodic"
    assert meta["patchOnly"] is only
    assert json.loads((folder / cp.MANIFEST).read_text()) == meta
    api = Mock()
    cp.publish(api, SimpleNamespace, "a/b", folder, "next", meta)
    api.create_commit.assert_called_once()
    api.upload_folder.assert_not_called()
    ops = {op.path_in_repo: op.path_or_fileobj for op in api.create_commit.call_args.kwargs["operations"]}
    expected = {cp.MANIFEST, cp.patch("model"), cp.patch("engram")}
    if only:
        expected.add("checkpoint_diff_state.json")
    else:
        expected.update((*target, "training_state.json"))
    assert set(ops) == expected
    remote = {name: data["sha256"] for name, data in (base[1] if only else target).items()}
    for role in cp.ROLES:
        name = cp.patch(role)
        blob = (folder / name).read_bytes()
        remote[name] = sha(blob)
        # Decode the wire frames independently, including a short final block.
        chunks = []
        while blob:
            n, = struct.unpack_from("<I", blob)
            chunks.append(zlib.decompress(blob[4:4+n]))
            blob = blob[4+n:]
        before = (base[0] / cp.full(role)).read_bytes()
        assert sha(bytes(a ^ b for a, b in zip(before, b"".join(chunks)))) == target[cp.full(role)]["sha256"]
    listing = Mock(ok=True)
    listing.json.return_value = [{"path": name, "lfs": {"oid": digest}} for name, digest in remote.items()]
    head = SimpleNamespace(ok=True, headers={"content-length": str(cp.BLOCK + 13)})
    with patch.object(server.requests, "get", return_value=listing), patch.object(server.requests, "head", return_value=head), \
         patch.multiple(server, _HF_REVISIONS=[], current_hf_revision=None, hf_files_info={}, hf_revision_global_step=0):
        assert server._set_hf_revision("b" * 40, 2, meta)
        entry = server._HF_REVISIONS[0]
        task = server._hf_metadata_from_entry(entry)
        assert task["checkpointDiff"] == meta
        for role in cp.ROLES:
            assert ("url" in task["files"][role]) is not only
            assert task["files"][role]["sha256"] == target[cp.full(role)]["sha256"]
        listing.json.return_value[-1]["lfs"]["oid"] = "0" * 64
        with pytest.raises(ValueError):
            server._set_hf_revision("c" * 40, 2, meta)
        assert server._HF_REVISIONS == [entry]


def test_intermediates_never_chain_and_manual_is_full(tmp_path, base, periodic):
    pub = server._HF_DIFF
    pub.remember(base[0], "a" * 40, 1, base[1], None)
    for step in (2, 3, 4):
        folder, info = snapshot(tmp_path, step)
        assert pub.prepare(folder, step, False) is None
        meta = pub.prepare(folder, step, True)
        assert meta["baseRevision"] == "a" * 40 and meta["baseStep"] == 1
        pub.remember(folder, "b" * 40, step, info, meta)
    folder, info = snapshot(tmp_path, 5)
    assert pub.prepare(folder, 5, True) is None
    pub.remember(folder, "c" * 40, 5, info, None)
    next_folder, _ = snapshot(tmp_path, 6)
    assert pub.prepare(next_folder, 6, True)["baseStep"] == 5


@pytest.mark.parametrize("reason", ["missing", "corrupt", "size", "ratio", "space", "retry", "same"])
def test_both_roles_or_neither(tmp_path, base, monkeypatch, reason):
    pub = seeded(base)
    folder, _ = snapshot(tmp_path, 2)
    src = pub.anchor[-1] / cp.full("engram")
    dest = folder / cp.full("engram")
    if reason == "missing":
        src.unlink()
    if reason == "corrupt":
        src.write_bytes(bytes(cp.BLOCK + 13))
    if reason == "size":
        dest.write_bytes(b"short")
    if reason == "ratio":
        dest.write_bytes(random.Random(123).randbytes(cp.BLOCK + 13))
    if reason == "same":
        dest.write_bytes(src.read_bytes())
    if reason == "space":
        monkeypatch.setattr(cp.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    assert pub.prepare(folder, 2, True, retry=reason == "retry") is None
    assert json.loads((folder / cp.MANIFEST).read_text()) == {}
    assert not list(folder.glob("*.xor.bin"))


@pytest.mark.parametrize("skip,codec", [(False, ""), (True, ""), (True, "unknown")])
def test_periodic_gate_precedes_assignment(skip, codec):
    with patch.object(server, "_HF_DIFF", cp.Publisher("periodic")), patch.object(server, "_matchmake") as match:
        with pytest.raises(server.HTTPException) as exc:
            server.get_task(SimpleNamespace(headers={"X-Client-Checkpoint-Diff": codec}), skip_weights=skip)
        assert exc.value.status_code == 426 and "checkpoint" in exc.value.detail
        match.assert_not_called()


def test_periodic_stream_request_from_patch_client_is_retryable():
    # A current client falls back to the stream after an HF failure: that must not read as
    # "update required", which both clients treat as a permanent stop.
    with patch.object(server, "_HF_DIFF", cp.Publisher("periodic")), patch.object(server, "_matchmake") as match:
        with pytest.raises(server.HTTPException) as exc:
            server.get_task(SimpleNamespace(headers={"X-Client-Checkpoint-Diff": cp.CODEC}), skip_weights=False)
        assert exc.value.status_code == 503 and exc.value.headers.get("Retry-After")
        match.assert_not_called()


@pytest.mark.parametrize("weights,waits", [
    ({"source": "coordinator", "reason": "hf_unavailable_or_step_mismatch"}, True),
    ({"source": "huggingface", "revision": "a" * 40}, False),
])
def test_periodic_never_points_a_client_at_the_stream(monkeypatch, weights, waits):
    pool = {"status": "training", "clients": ["ck"], "task_id": "t1", "pool_id": "p1", "base_step": 1}
    request = SimpleNamespace(headers={"X-Client-Checkpoint-Diff": cp.CODEC, "X-Client-SPK3": server.spk3.TAG})
    issue = Mock()
    monkeypatch.setitem(server.round_state, "is_aggregating", False)
    monkeypatch.setitem(server.round_state, "last_aggregation_time", 0)
    monkeypatch.setitem(server.dataset_info, "initialized", True)
    with patch.multiple(server, _HF_DIFF=cp.Publisher("periodic"), _banned_reason=Mock(return_value=None),
                        _version_gate=Mock(return_value=None), _delta_codec_gate=Mock(return_value=None),
                        _engram_codec_gate=Mock(return_value=None), _model_version_gate=Mock(return_value=None),
                        get_client_key=Mock(return_value="ck"), _capture_client_key=Mock(), get_client_ip=Mock(return_value="127.0.0.1"),
                        _free_disk_bytes=Mock(return_value=10**15),
                        _reconcile_training_assignment=Mock(return_value=True),
                        _round_time_left_s=Mock(return_value=10**6), _custom_dataset_for_key=Mock(return_value=None),
                        _is_power_client=Mock(return_value=False), _matchmake=Mock(return_value=pool),
                        _adaptive_decide_for_client=Mock(return_value=("pair", None)),
                        _client_locked_in_pool=Mock(return_value=True),
                        _build_task_payload=Mock(return_value={"taskId": "t1", "weights": weights}),
                        _note_task_issued=Mock(), _issue_ticket=issue, _ticket_info=Mock(return_value=None),
                        _persist_round_state=Mock()):
        monkeypatch.setitem(server.round_state, "participating_clients", {})
        response = server.get_task(request, skip_weights=True)
    if waits:
        assert response.headers.get("X-Status") == "wait"
        issue.assert_not_called()
    else:
        assert response.headers.get("X-Status") is None
        assert json.loads(response.body)["weights"]["source"] == "huggingface"
        issue.assert_called_once_with("ck", "t1")
