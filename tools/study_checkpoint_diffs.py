"""Offline sizing experiment for lossless BF16 checkpoint downloads.

Use only on local files you trust. No network, GPU, client cache or coordinator.
The default run uses synthetic byte patterns. --pair reads two local files and
uses temporary disk for one patch. No output files or new dependencies.
"""
import argparse
import hashlib
import io
import json
import random
import struct
import tempfile
import zlib
from pathlib import Path

BLOCK = 256 * 1024
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
CODEC = "xor-zlib-blocks-v1"


def prefix(name, dtype, elements, nbytes, meta=None):
    header = {name: {"dtype": dtype, "shape": [elements], "data_offsets": [0, nbytes]}}
    if meta is not None:
        header["__metadata__"] = meta
    data = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    data += b" " * (-len(data) % 8)
    return U64.pack(len(data)) + data


def xor(a, b):
    if len(a) != len(b):
        raise ValueError("different lengths")
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated input")
    return data


def digest(stream):
    stream.seek(0)
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(BLOCK), b""):
        value.update(block)
    return value.hexdigest()


def encode(base, target, frames, role):
    """Compare serialized bytes including safetensors headers, without float arithmetic."""
    base.seek(0)
    target.seek(0)
    old, new = hashlib.sha256(), hashlib.sha256()
    size = 0
    for after in iter(lambda: target.read(BLOCK), b""):
        before = read_exact(base, len(after))
        old.update(before)
        new.update(after)
        data = zlib.compress(xor(before, after), level=3)
        frames.write(U32.pack(len(data)))
        frames.write(data)
        size += len(after)
    if base.read(1) or not size:
        raise ValueError("a single hop needs equally sized, nonempty sources")
    meta = {"codec": CODEC, "role": role, "blockBytes": str(BLOCK),
            "sourceBytes": str(size), "baseSha256": old.hexdigest(), "targetSha256": new.hexdigest()}
    header = prefix("xor_frames", "U8", frames.tell(), frames.tell(), meta)
    return header, meta


def verify(base, header, frames, expected, expected_patch, emit=None):
    """Verify generated data against independent identities. Never install it."""
    if digest(base) != expected["baseSha256"]:
        raise ValueError("wrong base")
    if patch_hash(header, frames) != expected_patch:
        raise ValueError("wrong patch")
    # The caller supplies the exact header generated locally and the file boundaries.
    # A network reader needs an independent, bounded safetensors parser.
    if (expected["codec"] != CODEC or expected["blockBytes"] != str(BLOCK)
            or header != prefix("xor_frames", "U8", frames.tell(), frames.tell(), expected)):
        raise ValueError("incompatible metadata")
    frames.seek(0)
    base.seek(0)
    reconstructed = hashlib.sha256()
    remaining = int(expected["sourceBytes"])
    while remaining > 0:
        wanted = min(BLOCK, remaining)
        n, = U32.unpack(read_exact(frames, U32.size))
        if not 0 < n <= BLOCK + 1024:
            raise ValueError("invalid frame size")
        decoder = zlib.decompressobj()
        diff = decoder.decompress(read_exact(frames, n), wanted + 1)
        if len(diff) != wanted or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("invalid decompressed block")
        rebuilt = xor(read_exact(base, wanted), diff)
        reconstructed.update(rebuilt)
        if emit is not None:
            emit(rebuilt)
        remaining -= wanted
    if frames.read(1) or base.read(1) or reconstructed.hexdigest() != expected["targetSha256"]:
        raise ValueError("wrong reconstruction")


def patch_hash(header, frames):
    result = hashlib.sha256(header)
    frames.seek(0)
    for block in iter(lambda: frames.read(BLOCK), b""):
        result.update(block)
    return result.hexdigest()


def study(base, target, role, label):
    size = target.seek(0, 2)
    if not size or base.seek(0, 2) != size:
        print(label, "incompatible lengths, use full target")
        return "full"
    with tempfile.TemporaryFile() as frames:
        header, expected = encode(base, target, frames, role)
        length = len(header) + frames.tell()
        if digest(target) != expected["targetSha256"]:
            raise ValueError("target moved during comparison")
        verify(base, header, frames, expected, patch_hash(header, frames))
    if expected["baseSha256"] == expected["targetSha256"]:
        choice = "cache"
    else:
        choice = "patch" if length < size else "full"
    used = {"cache": 0, "patch": length, "full": size}[choice]
    print(f"{label}: full={size:,}, patch={length:,}, pick={choice}, transfer={used:,} bytes")
    return choice


def examples():
    rng = random.Random(41)
    body = rng.randbytes(BLOCK * 2)
    header = prefix("weights", "BF16", len(body) // 2, len(body))
    a = header + body
    b = bytearray(a)
    for index in rng.sample(range(len(body) // 2), len(body) // 32):
        b[len(header) + index * 2] ^= 1
    for name, data, pick in (("unchanged", a, "cache"), ("sparse bit flips", b, "patch"),
                             ("unrelated bytes", header + rng.randbytes(len(body)), "full"),
                             ("changed length", b[:-2], "full")):
        result = study(io.BytesIO(a), io.BytesIO(data), "model", name)
        assert result == pick

    frames = io.BytesIO()
    hdr, meta = encode(io.BytesIO(a), io.BytesIO(b), frames, "model")
    payload = frames.getvalue()
    sha = patch_hash(hdr, frames)
    rebuilt = io.BytesIO()
    verify(io.BytesIO(a), hdr, frames, meta, sha, rebuilt.write)
    assert rebuilt.getvalue() == b

    def must_fail(old=a, data=payload, metadata=None, patch_digest=sha):
        try:
            verify(io.BytesIO(old), hdr, io.BytesIO(data), metadata or meta, patch_digest)
        except (ValueError, zlib.error):
            return
        raise AssertionError("accepted invalid input")

    must_fail(old=b)
    must_fail(data=payload[:-1])
    must_fail(data=payload[:-1] + bytes([payload[-1] ^ 1]))
    must_fail(metadata={**meta, "role": "engram"})
    # Exercise frame validation independently of the outer patch checksum.
    malformed = U32.pack(BLOCK * 2) + payload[4:]
    must_fail(data=malformed, patch_digest=patch_hash(hdr, io.BytesIO(malformed)))
    # A valid patch stream still has to reconstruct the independently pinned target.
    wrong = {**meta, "targetSha256": "0" * 64}
    invalid = prefix("xor_frames", "U8", len(payload), len(payload), wrong)
    try:
        verify(io.BytesIO(a), invalid, frames, wrong, patch_hash(invalid, frames))
    except ValueError as exc:
        assert str(exc) == "wrong reconstruction"
    else:
        raise AssertionError("accepted wrong target")
    print("Synthetic round trip and negative cases passed. No fleet estimate.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep the assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, metavar=("OLD", "NEW"))
    parser.add_argument("--role", choices=("model", "engram"), default="model")
    args = parser.parse_args()
    if args.pair:
        with args.pair[0].open("rb") as before, args.pair[1].open("rb") as after:
            study(before, after, args.role, args.role)
    else:
        examples()
