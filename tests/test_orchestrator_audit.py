import json
import sqlite3

from crowdgpt_server.orchestrator.audit import AuditService
from crowdgpt_server.orchestrator.publication import PublicationService
from crowdgpt_server.orchestrator.records import (MERKLE_V1, MERKLE_V2, build_round_record,
                                                  record_hash, verify_merkle_proof)
from crowdgpt_server.orchestrator.state import StateStore
from crowdgpt_server.orchestrator.records import ZERO_ROOT


def _record(r, prev):
    return build_round_record(
        round_no=r, opened_at="2026-11-09T00:00:00Z", closed_at="2026-11-09T01:00:00Z",
        base_weights="a" * 64, aggregate_weights="b" * 64, leader="node-aaaaaaaaaaaaaaaa",
        witnesses=(), tickets_root="1" * 64, submissions_root="2" * 64,
        deltas_root="3" * 64, prev_record_hash=prev, eval=None,
        bytes_down=1, bytes_up=2, code_versions=("3.2",))


def test_inclusion_proof_and_chain(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    pub = PublicationService(store, tmp_path / "rounds.jsonl")
    prev = None
    for r in range(1, 5):
        rec = _record(r, prev); prev = record_hash(rec)
        pub.publish_round(r, rec)
    audit = AuditService(pub)
    cp = audit.checkpoint()
    assert cp["count"] == 4 and len(cp["root"]) == 64
    inc = audit.inclusion(3)
    assert inc["valid"] is True
    assert audit.verify_chain()["ok"] is True
    # Editing one record breaks its inclusion proof.
    edited = pub.get_round(3)["record"]; edited["bytes"]["up"] = 999
    assert record_hash(edited) != inc["leaf"]
    store.close()


def test_inclusion_proof_is_ng_protocol_v2(tmp_path):
    store = StateStore(tmp_path / "state.sqlite3")
    pub = PublicationService(store, tmp_path / "rounds.jsonl")
    prev = None
    for r in range(1, 4):
        rec = _record(r, prev); prev = record_hash(rec)
        pub.publish_round(r, rec)
    inc = AuditService(pub).inclusion(2)
    assert inc["merkle"] == MERKLE_V2
    assert all(set(step) == {"side", "hash"} for step in inc["proof"])
    assert verify_merkle_proof(inc["leaf"], inc["proof"], inc["root"], MERKLE_V2) is True
    assert AuditService(pub).checkpoint()["merkle"] == MERKLE_V2
    # New rows and JSONL lines say which tree their roots use.
    assert pub.get_round(2)["merkle"] == MERKLE_V2
    line = json.loads((tmp_path / "rounds.jsonl").read_text().splitlines()[0])
    assert line["merkle"] == MERKLE_V2
    store.close()


def test_rows_from_older_servers_read_as_v1(tmp_path):
    # A database written before the merkle column: the column is added on open
    # and the old row reads as version 1.
    path = tmp_path / "state.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE publications (round INTEGER PRIMARY KEY, "
                 "record TEXT NOT NULL, published_at REAL NOT NULL)")
    conn.execute("INSERT INTO publications VALUES(1, ?, 1.0)",
                 (json.dumps(_record(1, None)),))
    conn.commit(); conn.close()
    store = StateStore(path)
    pub = PublicationService(store)
    assert pub.get_round(1)["merkle"] == MERKLE_V1
    pub.publish_round(2, _record(2, None))
    assert [r["merkle"] for r in pub.all_rounds()] == [MERKLE_V1, MERKLE_V2]
    store.close()
