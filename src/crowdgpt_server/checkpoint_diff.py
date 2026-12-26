"""Optional one-hop BF16 checkpoint publishing. Called under hf_upload_lock, outside _apply_lock."""
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor

LOG = logging.getLogger("server")
CODEC = "xor-zlib-v1"
ROLES = ("model", "engram")
BLOCK = 256 * 1024
MANIFEST = "checkpoint_diff.json"


def full(role):
    return role + "_bf16.safetensors"


def patch(role):
    return role + "_bf16.xor.bin"


def _frame(before, after):
    bits = int.from_bytes(before, "little") ^ int.from_bytes(after, "little")
    data = zlib.compress(bits.to_bytes(len(before), "little"), 3)
    return struct.pack("<I", len(data)) + data


def _encode(old, new, out, base_hash):
    """Bound the working set to eight outstanding blocks. Hash the bytes actually read."""
    size = new.stat().st_size
    if not 0 < size <= 4 * 1024**3 or old.stat().st_size != size:
        raise ValueError("incompatible checkpoint sizes")
    src, dst, delta = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    pending = deque()
    with old.open("rb") as a, new.open("rb") as b, out.open("xb") as f, ThreadPoolExecutor(4) as pool:
        def write():
            part = pending.popleft().result()
            delta.update(part)
            f.write(part)
            if f.tell() * 10 > size * 9:
                raise ValueError("less than 10% savings")
        for offset in range(0, size, BLOCK):
            count = min(BLOCK, size - offset)
            before, after = a.read(count), b.read(count)
            if len(before) != count or len(after) != count:
                raise ValueError("short checkpoint")
            src.update(before)
            dst.update(after)
            pending.append(pool.submit(_frame, before, after))
            if len(pending) >= 8:
                write()
        while pending:
            write()
        if a.read(1) or b.read(1) or src.hexdigest() != base_hash:
            raise ValueError("base changed")
    if src.digest() == dst.digest():
        raise ValueError("unchanged role")
    return dict(baseSha256=base_hash, targetSha256=dst.hexdigest(), size=size,
                patchSha256=delta.hexdigest(), patchSize=out.stat().st_size)


class Publisher:
    """One local full base, never a chain. A restart always seeds a fresh full base."""

    @classmethod
    def from_env(cls, model_version, hf_enabled):
        if model_version != "v1.7" or not hf_enabled:
            return cls("off")
        return cls(os.getenv("CROWDGPT_HF_PATCH_MODE", "").strip() or "periodic")

    @property
    def min_client_version(self):
        # Only periodic can publish a revision without full target weights.
        return "4.56" if self.mode == "periodic" else ""

    def __init__(self, mode):
        self.mode = mode if mode in ("paired", "periodic") else "off"
        self.anchor = None
        self.since_full = 0

    def prepare(self, folder, step, intermediate, *, retry=False):
        if self.mode == "off":
            return None
        # A regular full publication supersedes any previous manifest at this path.
        manifest = folder / MANIFEST
        manifest.write_text("{}", encoding="ascii")
        if retry or not self.anchor:
            return None
        revision, base_step, hashes, cache = self.anchor
        only = self.mode == "periodic"
        if step <= base_step or (only and (not intermediate or self.since_full >= 3)):
            return None
        try:
            if shutil.disk_usage(folder).free < sum((folder/full(r)).stat().st_size for r in ROLES) + 2**30:
                raise ValueError("low disk space")
            rows = {r: _encode(cache/full(r), folder/full(r), folder/patch(r), hashes[r]) for r in ROLES}
            meta = dict(codec=CODEC, baseRevision=revision, baseStep=base_step,
                        step=step, patchOnly=only, files=rows)
            manifest.write_text(json.dumps(meta, sort_keys=True), encoding="ascii")
            return meta
        except (OSError, ValueError, zlib.error) as exc:
            LOG.warning("Using full BF16 checkpoint: %s", exc)
            for role in ROLES:
                (folder/patch(role)).unlink(missing_ok=True)
            manifest.write_text("{}", encoding="ascii")
            return None

    def remember(self, folder, revision, step, info, meta):
        if self.mode == "off":
            return
        if meta and meta["patchOnly"]:
            self.since_full += 1
            return
        self.anchor = None
        self.since_full = 0
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            return
        hashes = {r: info[full(r)].get("sha256") for r in ROLES}
        if not all(re.fullmatch(r"[a-f0-9]{64}", h or "") for h in hashes.values()):
            return
        cache = folder.parent / ".hf-bf16-base"
        try:
            cache.mkdir(mode=0o700, exist_ok=True)
            for r in ROLES:
                # The upload folder and cache share a filesystem. Avoid a 2 GB copy.
                dest = cache/full(r)
                dest.unlink(missing_ok=True)
                os.link(folder/full(r), dest)
            self.anchor = revision, step, hashes, cache
        except OSError as exc:
            LOG.warning("Cannot retain HF patch base. Next publish will be full: %s", exc)


def publish(api, operation, repo, folder, message, meta):
    """One commit. On intermediate publishes the public full weights and their state stay together."""
    if not meta:
        return api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model", commit_message=message)
    if meta["patchOnly"]:
        names = {MANIFEST: MANIFEST, "checkpoint_diff_state.json": "training_state.json"}
        names.update({patch(r): patch(r) for r in ROLES})
    else:
        names = {p.name: p.name for p in folder.iterdir() if p.is_file()}
    ops = [operation(path_in_repo=name, path_or_fileobj=str(folder/local)) for name, local in names.items()]
    return api.create_commit(repo_id=repo, repo_type="model", operations=ops, commit_message=message)


def verified_files(info, remote, meta):
    """Compare HF object identities with the bytes hashed during encoding, before advertising."""
    result = {}
    for role in ROLES:
        row = meta["files"][role]
        old = info.get(full(role), {})
        expected = row["baseSha256" if meta["patchOnly"] else "targetSha256"]
        if (old.get("sha256") != expected or old.get("size") != row["size"]
                or remote.get(patch(role)) != row["patchSha256"]):
            raise ValueError("HF checkpoint identities differ from the upload")
        result[full(role)] = dict(size=row["size"], sha256=row["targetSha256"])
    return result
