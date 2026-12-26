import time
from pathlib import Path

import pytest

from crowdgpt_server.orchestrator.objects import LocalObjectStore


def store(tmp_path):
    return LocalObjectStore(tmp_path / "objects", secret=b"s" * 32,
                            url_base="https://objects.example.test/put")


def test_grant_is_scoped_and_expires(tmp_path):
    s = store(tmp_path)
    sha = "a" * 64
    grant = s.grant_put("deltas/r1/a.bin", sha, expires_s=60)
    assert grant.url.startswith("https://objects.example.test/put/deltas/r1/a.bin?")
    assert s.verify("deltas/r1/a.bin", int(grant.expires_at), sha,
                    grant.url.split("sig=")[1]) is True
    assert s.verify("deltas/r1/other.bin", int(grant.expires_at), sha,
                    grant.url.split("sig=")[1]) is False
    assert s.verify("deltas/r1/a.bin", int(time.time()) - 1, sha,
                    grant.url.split("sig=")[1]) is False


def test_put_verifies_hash_and_rejects_traversal(tmp_path):
    s = store(tmp_path)
    payload = b"delta-bytes"
    import hashlib
    sha = hashlib.sha256(payload).hexdigest()
    assert s.put("deltas/r1/a.bin", payload, expected_sha256=sha)["size"] == len(payload)
    assert s.verify_file("deltas/r1/a.bin", sha) is True
    with pytest.raises(ValueError):
        s.put("deltas/r1/b.bin", payload, expected_sha256="b" * 64)
    with pytest.raises(ValueError):
        s.grant_put("../escape.bin", sha)
    assert s.path_for("deltas/r1/a.bin").read_bytes() == payload


def test_safe_key_rejects_backslashes_null_and_dot_segments(tmp_path):
    s = store(tmp_path)
    sha = "a" * 64
    for bad in (
        "deltas\\..\\escape.bin",
        "deltas/a\x00.bin",
        "deltas/./a.bin",
        "deltas//a.bin",
        "C:escape.bin",
    ):
        with pytest.raises(ValueError):
            s.path_for(bad)
        assert s.verify(bad, int(time.time()) + 60, sha, "sig") is False


def test_commit_file_falls_back_on_exdev_cross_device_link(tmp_path):
    import errno
    import hashlib
    from unittest import mock

    s = store(tmp_path)
    src = tmp_path / "incoming.part"
    payload = b"cross-mount-delta-payload"
    src.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()

    real_replace = __import__("os").replace

    def fake_replace(a, b):
        if Path(a) == src:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_replace(a, b)

    with mock.patch("crowdgpt_server.orchestrator.objects.os.replace", side_effect=fake_replace):
        info = s.commit_file("deltas/r2/moved.bin", src, expected_sha256=sha)

    assert info["size"] == len(payload)
    assert info["sha256"] == sha
    assert s.path_for("deltas/r2/moved.bin").read_bytes() == payload
    assert not src.exists()
