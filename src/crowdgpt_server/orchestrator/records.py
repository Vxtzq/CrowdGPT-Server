"""Canonical, signed round records and Merkle roots.

This mirrors the ``ng-1`` wire objects in ``crowdgpt_ng/protocol.py`` without
importing the client package: the server must be deployable on its own.
Hashes are SHA-256 over sorted-key compact JSON; losses are decimal strings.

Merkle roots and proofs use the ng protocol tree (``MERKLE_V2``), so they can be
checked with ``crowdgpt_ng/protocol.py``. Servers before it used another tree
(``MERKLE_V1``: each leaf hashed once more, proof key ``position``). Published
rounds carry a ``merkle`` version next to the record; a row without one was
built with version 1, and this module can still check it.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Iterable, Optional, Sequence

from .identity import NodeIdentity

SCHEMA = "ng-1"
ZERO_ROOT = "0" * 64


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_of(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


MERKLE_V1 = 1
MERKLE_V2 = 2
# Construction used for new roots and proofs. Version 2 is the one in
# crowdgpt_ng/protocol.py. Version 1 is what servers before it wrote; it is kept
# so that rounds already published can still be checked.
MERKLE_VERSION = MERKLE_V2

_HEX64 = re.compile(r"[0-9a-f]{64}")
_EMPTY_ROOT = hashlib.sha256(b"").hexdigest()


def _node(left: str, right: str) -> str:
    return hashlib.sha256(bytes.fromhex(left) + bytes.fromhex(right)).hexdigest()


def _hex_leaf(value) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError("merkle leaf must be 64 lowercase hex characters")
    return value


def _first_level(leaves: Iterable[str], version: int) -> list[str]:
    if version == MERKLE_V2:
        return sorted(_hex_leaf(x) for x in leaves)
    if version == MERKLE_V1:
        nodes = sorted(str(x).lower() for x in leaves)
        return [hashlib.sha256(x.encode("utf-8")).hexdigest() for x in nodes]
    raise ValueError(f"unknown merkle version {version!r}")


def merkle_root(leaves: Iterable[str], version: int = MERKLE_VERSION) -> str:
    """Sorted-leaf Merkle root with duplicate-last.

    Version 2 (the default) matches ng protocol: the leaves must be SHA-256 hex
    digests and are sorted and used as the first level as they are. Version 1
    lower-cases each leaf and hashes it once more as a UTF-8 string first; it
    is only here to check rounds published before version 2.
    """
    level = _first_level(leaves, version)
    if not level:
        return _EMPTY_ROOT
    while len(level) > 1:
        if len(level) % 2: level.append(level[-1])
        level = [_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(leaves: Iterable[str], index: int,
                 version: int = MERKLE_VERSION) -> list[dict]:
    """Inclusion proof for the leaf at ``index`` of the sorted leaves.

    Version 2 steps are ``{"side", "hash"}`` as in ng protocol, where side says
    where the sibling sits. Version 1 steps are ``{"position", "hash"}``, where
    position says where the current node sits.
    """
    level = _first_level(leaves, version)
    if not level: raise ValueError("empty tree")
    if not 0 <= index < len(level): raise ValueError("index out of range")
    pos = index
    proof = []
    while len(level) > 1:
        if len(level) % 2: level.append(level[-1])
        sibling = pos ^ 1
        if version == MERKLE_V2:
            proof.append({"side": "left" if sibling < pos else "right",
                          "hash": level[sibling]})
        else:
            proof.append({"position": "right" if pos % 2 == 0 else "left",
                          "hash": level[sibling]})
        level = [_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
        pos //= 2
    return proof


def verify_merkle_proof(leaf: str, proof: Sequence[dict], root: str,
                        version: Optional[int] = None) -> bool:
    """Check an inclusion proof against a root.

    Without ``version`` the proof's keys decide: ``side`` steps are version 2,
    ``position`` steps are version 1. A proof with no steps is checked as
    version 2 unless a version is given.
    """
    try:
        if version is None:
            version = MERKLE_V1 if proof and "position" in proof[0] else MERKLE_V2
        if version == MERKLE_V2:
            cur = _hex_leaf(leaf)
            for step in proof:
                h = _hex_leaf(step["hash"])
                if step["side"] == "left": cur = _node(h, cur)
                elif step["side"] == "right": cur = _node(cur, h)
                else: return False
        elif version == MERKLE_V1:
            cur = hashlib.sha256(str(leaf).lower().encode("utf-8")).hexdigest()
            for step in proof:
                h = step["hash"]
                cur = _node(cur, h) if step["position"] == "right" else _node(h, cur)
        else:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    return cur == root


def build_node_record(*, node_id: str, pubkey: str, endpoints: Sequence[str],
                      roles: Sequence[str], software_version: str, started_at: str,
                      bond_rounds: int = 0, status: str = "active") -> dict:
    return {"schema": SCHEMA, "node_id": node_id, "pubkey": pubkey,
            "endpoints": list(endpoints), "roles": list(roles),
            "software_version": software_version, "started_at": started_at,
            "bond_rounds": int(bond_rounds), "status": status}


def build_step_receipt(*, ticket_id: str, round_no: int, client_id: str,
                       base_weights: str, tokens: int, steps: int,
                       loss_samples: Sequence[str], loss_mean: Optional[str],
                       fingerprint_root: Optional[str], code_version: str,
                       device: dict, started_at: str, finished_at: str,
                       nonce: str) -> dict:
    return {"schema": SCHEMA, "ticket_id": ticket_id, "round": int(round_no),
            "client_id": client_id, "base_weights": base_weights,
            "tokens": int(tokens), "steps": int(steps),
            "loss_samples": list(loss_samples), "loss_mean": loss_mean,
            "fingerprint_root": fingerprint_root, "code_version": code_version,
            "device": dict(device), "started_at": started_at,
            "finished_at": finished_at, "nonce": nonce}


def build_round_record(*, round_no: int, opened_at: str, closed_at: str,
                       base_weights: str, aggregate_weights: str, leader: str,
                       witnesses: Sequence[str], tickets_root: str,
                       submissions_root: str, deltas_root: str,
                       prev_record_hash: Optional[str], eval: Optional[dict],
                       bytes_down: int, bytes_up: int,
                       code_versions: Sequence[str]) -> dict:
    return {"schema": SCHEMA, "round": int(round_no), "opened_at": opened_at,
            "closed_at": closed_at, "base_weights": base_weights,
            "aggregate_weights": aggregate_weights, "leader": leader,
            "witnesses": list(witnesses), "tickets_root": tickets_root,
            "submissions_root": submissions_root, "deltas_root": deltas_root,
            "prev_record_hash": prev_record_hash, "eval": eval,
            "bytes": {"down": int(bytes_down), "up": int(bytes_up)},
            "code_versions": list(code_versions), "certificate": []}


def signing_payload(record: dict) -> dict:
    body = dict(record)
    body.pop("certificate", None)
    return body


def record_hash(record: dict) -> str:
    return digest_of(signing_payload(record))


def sign_record(record: dict, identity: NodeIdentity, node_id: str) -> dict:
    sig = identity.sign(canonical_json(signing_payload(record)).encode("utf-8"))
    cert = {"node": node_id, "pubkey": identity.public_key_hex, "sig": sig}
    body = dict(record)
    body["certificate"] = list(body.get("certificate") or []) + [cert]
    return body


def verify_certificate(record: dict, cert: dict, *, expected_pubkey: Optional[str] = None) -> bool:
    if expected_pubkey and cert.get("pubkey") != expected_pubkey:
        return False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(cert["pubkey"]))
        pub.verify(bytes.fromhex(cert["sig"]),
                   canonical_json(signing_payload(record)).encode("utf-8"))
        return True
    except Exception:
        return False


def verify_client_receipt(receipt: dict, pubkey: str, signature: str) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey))
        pub.verify(bytes.fromhex(signature),
                   canonical_json(receipt).encode("utf-8"))
        return True
    except Exception:
        return False


__all__ = [
    "MERKLE_V1", "MERKLE_V2", "MERKLE_VERSION", "SCHEMA", "ZERO_ROOT", "build_node_record", "build_round_record",
    "build_step_receipt", "canonical_json", "digest_of", "merkle_root",
    "merkle_proof", "record_hash", "sign_record", "signing_payload",
    "verify_certificate", "verify_client_receipt", "verify_merkle_proof",
]
