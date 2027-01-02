import hashlib
import time

import pytest

from crowdgpt_server.orchestrator.identity import NodeIdentity
from crowdgpt_server.orchestrator.nodes import NodeRegistry, local_node_record, node_id_for
from crowdgpt_server.orchestrator.records import (MERKLE_V1, MERKLE_V2, MERKLE_VERSION, ZERO_ROOT,
                                                  build_round_record, merkle_proof, merkle_root,
                                                  record_hash, sign_record, verify_certificate,
                                                  verify_merkle_proof)
from crowdgpt_server.orchestrator.state import StateStore


def _record(leader="node-aaaaaaaaaaaaaaaa"):
    return build_round_record(
        round_no=5, opened_at="2026-11-09T00:00:00Z", closed_at="2026-11-09T04:00:00Z",
        base_weights="a" * 64, aggregate_weights="b" * 64, leader=leader,
        witnesses=(), tickets_root="1" * 64, submissions_root="2" * 64,
        deltas_root="3" * 64, prev_record_hash=ZERO_ROOT, eval=None,
        bytes_down=100, bytes_up=200, code_versions=("3.2",),
    )


def test_leader_signature_and_tamper_rejection():
    leader = NodeIdentity.generate()
    node = node_id_for(leader)
    signed = sign_record(_record(node), leader, node)
    assert len(signed["certificate"]) == 1
    assert verify_certificate(signed, signed["certificate"][0]) is True
    tampered = dict(signed); tampered["bytes"] = {"down": 1, "up": 200}
    assert verify_certificate(tampered, signed["certificate"][0]) is False
    wrong = NodeIdentity.generate()
    assert verify_certificate(signed, signed["certificate"][0],
                              expected_pubkey=wrong.public_key_hex) is False


def test_witness_cosignature():
    leader = NodeIdentity.generate(); witness = NodeIdentity.generate()
    rec = _record(node_id_for(leader))
    rec = sign_record(rec, leader, node_id_for(leader))
    rec = sign_record(rec, witness, node_id_for(witness))
    assert len(rec["certificate"]) == 2
    assert all(verify_certificate(rec, c) for c in rec["certificate"])


def test_ticket_and_round_record_hash_stability():
    rec = _record()
    assert record_hash(rec) == record_hash(dict(rec))
    other = dict(rec); other["round"] = 6
    assert record_hash(rec) != record_hash(other)


def test_merkle_root_duplicate_last():
    assert merkle_root([]) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    a, b = "a" * 64, "b" * 64
    assert merkle_root([a]) == a  # one leaf is its own root, as in ng protocol
    ab = merkle_root([a, b])
    assert ab != merkle_root([a])
    # sorted leaves: order does not matter
    assert merkle_root([b, a]) == ab
    # old rounds: version 1 still gives what servers before version 2 wrote
    assert merkle_root(["a"], MERKLE_V1) == hashlib.sha256(b"a").hexdigest()
    assert merkle_root(["b", "a"], MERKLE_V1) == merkle_root(["a", "b"], MERKLE_V1)


# Shared vector: the same leaves, root and proof are in the client's ng
# protocol tests. Leaves are sha256("leaf-0") .. sha256("leaf-4").
VECTOR_LEAVES = [hashlib.sha256(f"leaf-{i}".encode()).hexdigest() for i in range(5)]
VECTOR_ROOT = "67598a361b65f06bc4863f2dc60b138a1239ce9f818a4864a9f73ef65da9e1a9"
VECTOR_LEAF = VECTOR_LEAVES[2]
VECTOR_PROOF = [
    {"side": "left", "hash": "4140bf0e8569ed03ec838871ff2f190e9b3ea86bc083d7e9901049f75f00e855"},
    {"side": "right", "hash": "c6d5c441eb6be54098c9de771a7f1a4c2edbb81e85d0fadf338a7eeac5640009"},
    {"side": "right", "hash": "756bfa18e2d607e5c61d26a13cdd8802d917eb8ad418049147788c088f955e44"},
]
VECTOR_V1_ROOT = "864aea8e5f35bd14ee4e7225300a628a75427233a4a377dfabb111ed7ae04d2f"


def test_merkle_shared_vector_matches_ng_protocol():
    assert MERKLE_VERSION == MERKLE_V2
    assert merkle_root(VECTOR_LEAVES) == VECTOR_ROOT
    idx = sorted(VECTOR_LEAVES).index(VECTOR_LEAF)
    assert merkle_proof(VECTOR_LEAVES, idx) == VECTOR_PROOF
    assert verify_merkle_proof(VECTOR_LEAF, VECTOR_PROOF, VECTOR_ROOT) is True
    assert verify_merkle_proof(VECTOR_LEAVES[0], VECTOR_PROOF, VECTOR_ROOT) is False
    bad = [dict(VECTOR_PROOF[0], side="up")] + VECTOR_PROOF[1:]
    assert verify_merkle_proof(VECTOR_LEAF, bad, VECTOR_ROOT) is False
    with pytest.raises(ValueError):
        merkle_root(["not-a-digest"])


def test_merkle_v1_proofs_still_verify():
    assert merkle_root(VECTOR_LEAVES, MERKLE_V1) == VECTOR_V1_ROOT
    for idx, leaf in enumerate(sorted(VECTOR_LEAVES)):
        proof = merkle_proof(VECTOR_LEAVES, idx, MERKLE_V1)
        assert all(set(step) == {"position", "hash"} for step in proof)
        assert verify_merkle_proof(leaf, proof, VECTOR_V1_ROOT) is True
        assert verify_merkle_proof(leaf, proof, VECTOR_V1_ROOT, MERKLE_V1) is True
        assert verify_merkle_proof(leaf, proof, VECTOR_ROOT, MERKLE_V2) is False


def test_node_rotation_overlap_window(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    reg = NodeRegistry(store)
    old = NodeIdentity.generate(); new = NodeIdentity.generate()
    old_rec = local_node_record(old, endpoints=["https://old.example"],
                                roles=["leader"], software_version="3.2",
                                started_at="2026-11-09T00:00:00Z")
    old_node = reg.register(old_rec, valid_from=time.time() - 100)
    rec = local_node_record(new, endpoints=["https://new.example"],
                            roles=["leader"], software_version="3.2",
                            started_at="2026-11-09T00:00:00Z")
    now = time.time()
    new_node = reg.rotate(old_node, rec, overlap_s=2.0)
    assert reg.resolve(old_node.node_id, old_node.pubkey, at=now + 1).pubkey == old_node.pubkey
    assert reg.resolve(new_node.node_id, new_node.pubkey, at=now + 1).pubkey == new_node.pubkey
    assert reg.resolve(old_node.node_id, old_node.pubkey, at=now + 10) is None
    assert {n.pubkey for n in reg.active(at=now + 10)} == {new_node.pubkey}
    store.close()


# Same numbers as the client's tests/test_ng/test_merkle_vector.py, so both sides build one tree.
SHARED_LEAVES = ["ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb", "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d", "2e7d2c03a9507ae265ecf5b5356885a53393a2029d241394997265a1a25aefc6"]
SHARED_ROOT = "ca4d6f43563a356ecda2e7aa848c173a1b76209fa09c7dab27b6d4b1e27332e1"
SHARED_PROOFS = [{"leaf": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb", "proof": [{"side": "right", "hash": "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"}, {"side": "left", "hash": "749b7ca2a54111005e8fd558804ff78333d14b32de9bb15efb5ab282c4dadc81"}]}, {"leaf": "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d", "proof": [{"side": "left", "hash": "2e7d2c03a9507ae265ecf5b5356885a53393a2029d241394997265a1a25aefc6"}, {"side": "right", "hash": "251a262291b87cb3c93a6ed71865da1f2c090c3d0196661a8f4a705b65836f71"}]}, {"leaf": "2e7d2c03a9507ae265ecf5b5356885a53393a2029d241394997265a1a25aefc6", "proof": [{"side": "right", "hash": "3e23e8160039594a33894f6564e1b1348bbd7a0088d42c4acb73eeaed59c009d"}, {"side": "right", "hash": "251a262291b87cb3c93a6ed71865da1f2c090c3d0196661a8f4a705b65836f71"}]}]


def test_shared_vector_matches_client():
    assert merkle_root(SHARED_LEAVES) == SHARED_ROOT
    for step in SHARED_PROOFS:
        i = sorted(SHARED_LEAVES).index(step["leaf"])
        assert merkle_proof(SHARED_LEAVES, i) == step["proof"]
        assert verify_merkle_proof(step["leaf"], step["proof"], SHARED_ROOT)
