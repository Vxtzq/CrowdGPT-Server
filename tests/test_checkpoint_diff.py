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


def test_intermediates_never_chain_and_manual_is_full(tmp_path, base):
    pub = seeded(base)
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


@pytest.mark.parametrize("skip,codec", [(False, cp.CODEC), (True, ""), (True, "unknown")])
def test_periodic_gate_precedes_assignment(skip, codec):
    with patch.object(server, "_HF_DIFF", cp.Publisher("periodic")), patch.object(server, "_matchmake") as match:
        with pytest.raises(server.HTTPException) as exc:
            server.get_task(SimpleNamespace(headers={"X-Client-Checkpoint-Diff": codec}), skip_weights=skip)
        assert exc.value.status_code == 426 and "checkpoint" in exc.value.detail
        match.assert_not_called()
