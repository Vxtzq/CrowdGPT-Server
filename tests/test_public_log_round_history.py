"""Regression tests for PublicLog round history accounting and mid-round restart durability."""
from __future__ import annotations

import json
import math
from pathlib import Path

from crowdgpt_server.public_log import PublicLog


def test_solo_and_paired_pools_exact_counts_and_weighted_loss(tmp_path):
    pub = PublicLog(tmp_path)
    # Solo pool (1 delta)
    pub.note_pool_losses(41, "p_solo", [(3.2, 5_000_000)], step=10)
    # Paired pool (2 deltas with distinct losses and token counts)
    pub.note_pool_losses(41, "p_pair", [(2.8, 4_000_000), (3.4, 6_000_000)], step=11)
    # Paired pool where one delta omitted loss -> still 1 surviving pool, 1 valid loss delta
    pub.note_pool_losses(41, "p_partial", [(3.0, 5_000_000), (None, 5_000_000)], step=12)
    # Pool with only invalid losses -> ignored
    pub.note_pool_losses(
        41,
        "p_invalid",
        [(None, 1_000_000), (float("nan"), 1_000_000), (0.0, 1_000_000), (-1.0, 1_000_000), (True, 1_000_000)],
        step=13,
    )

    row = pub.end_round(41, step=14, applied=True, heldout=2.95, extra={"note": "ok"})

    expected_tok = 5_000_000 + 4_000_000 + 6_000_000 + 5_000_000
    expected_loss = round(
        (3.2 * 5_000_000 + 2.8 * 4_000_000 + 3.4 * 6_000_000 + 3.0 * 5_000_000) / expected_tok,
        5,
    )
    assert row["round"] == 41
    assert row["step"] == 14
    assert row["applied"] is True
    assert row["pools"] == 3
    assert row["deltas"] == 4
    assert row["tokens"] == expected_tok
    assert row["loss"] == expected_loss
    assert row["lossMin"] == 2.8
    assert row["lossMax"] == 3.4
    assert row["heldoutLoss"] == 2.95
    assert row["note"] == "ok"
    assert len(pub.pools) == 3
    assert len(pub.rounds) == 1
    assert pub.rounds[-1] == row


def test_mid_round_restart_matches_uninterrupted_round_exactly(tmp_path):
    pools_before = [
        ("p1", [(3.25, 5_000_000)], 10),
        ("p2", [(2.75, 4_000_000), (3.55, 6_000_000)], 11),
        ("p3", [(3.10, 3_500_000)], 12),
    ]
    pools_after = [
        ("p4", [(2.90, 4_500_000), (3.05, 4_500_000)], 13),
        ("p5", [(2.85, 5_500_000)], 14),
    ]

    # Reference uninterrupted run
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    ref = PublicLog(ref_dir)
    for pid, samples, step in pools_before + pools_after:
        ref.note_pool_losses(45, pid, samples, step)
    expected = ref.end_round(45, step=15, applied=True, heldout=2.98)

    # Run with mid-round restart
    rst_dir = tmp_path / "rst"
    rst_dir.mkdir()
    pub1 = PublicLog(rst_dir)
    for pid, samples, step in pools_before:
        pub1.note_pool_losses(45, pid, samples, step)
    pub1.export_static()

    pub2 = PublicLog(rst_dir)
    for pid, samples, step in pools_after:
        pub2.note_pool_losses(45, pid, samples, step)
    actual = pub2.end_round(45, step=15, applied=True, heldout=2.98)
    pub2.export_static()

    for key in ("round", "step", "applied", "pools", "deltas", "tokens", "loss", "lossMin", "lossMax", "heldoutLoss"):
        assert actual[key] == expected[key], f"mismatch on {key}: {actual[key]} != {expected[key]}"
    assert actual["pools"] == 5
    assert actual["deltas"] == 7
    assert len(pub2.pools) == 5

    # After end_round + export_static, pendingRounds must be cleared.
    saved = json.loads((rst_dir / "loss_history.json").read_text(encoding="utf-8"))
    assert saved["pendingRounds"] == {}
    assert len(saved["rounds"]) == 1
    assert saved["rounds"][0]["pools"] == 5
    assert saved["rounds"][0]["deltas"] == 7


def test_multiple_mid_round_restarts_in_same_round(tmp_path):
    pub = PublicLog(tmp_path)
    pub.note_pool_losses(41, "p1", [(3.4, 2_000_000)], step=1)
    pub.export_static()

    pub = PublicLog(tmp_path)
    pub.note_pool_losses(41, "p2", [(2.6, 3_000_000), (3.8, 3_000_000)], step=2)
    pub.export_static()

    pub = PublicLog(tmp_path)
    pub.note_pool_losses(41, "p3", [(3.0, 2_000_000)], step=3)
    row = pub.end_round(41, step=4, applied=True)

    assert row["pools"] == 3
    assert row["deltas"] == 4
    assert row["tokens"] == 10_000_000
    assert row["loss"] == round((3.4 * 2 + 2.6 * 3 + 3.8 * 3 + 3.0 * 2) / 10, 5)
    assert row["lossMin"] == 2.6
    assert row["lossMax"] == 3.8


def test_mid_round_restart_with_zero_post_restart_pools(tmp_path):
    pub1 = PublicLog(tmp_path)
    pub1.note_pool_losses(41, "p1", [(3.2, 5_000_000)], step=10)
    pub1.note_pool_losses(41, "p2", [(2.9, 4_000_000), (3.3, 4_000_000)], step=11)
    pub1.export_static()

    pub2 = PublicLog(tmp_path)
    row = pub2.end_round(41, step=12, applied=True)

    assert row["pools"] == 2
    assert row["deltas"] == 3
    assert row["tokens"] == 13_000_000
    assert row["lossMin"] == 2.9
    assert row["lossMax"] == 3.3
    assert row["loss"] == round((3.2 * 5 + 2.9 * 4 + 3.3 * 4) / 13, 5)
    assert len(pub2.rounds) == 1


def test_duplicate_pool_id_deduplicated_in_memory_and_across_restart(tmp_path):
    pub1 = PublicLog(tmp_path)
    pub1.note_pool_losses(41, "p1", [(3.0, 5_000_000)], step=10)
    # Duplicate in-memory call for the same (round, pool_id)
    pub1.note_pool_losses(41, "p1", [(3.0, 5_000_000)], step=10)
    pub1.note_pool_losses(41, "p2", [(2.8, 4_000_000), (3.2, 4_000_000)], step=11)
    pub1.export_static()

    pub2 = PublicLog(tmp_path)
    # Duplicate call replayed after restart
    pub2.note_pool_losses(41, "p2", [(2.8, 4_000_000), (3.2, 4_000_000)], step=11)
    pub2.note_pool_losses(41, "p3", [(2.9, 6_000_000)], step=12)
    row1 = pub2.end_round(41, step=13, applied=True)

    assert row1["pools"] == 3
    assert row1["deltas"] == 4
    assert row1["tokens"] == 19_000_000
    assert len(pub2.pools) == 3

    # Reusing the same pool_id string in a subsequent round is allowed.
    pub2.note_pool_losses(42, "p1", [(2.7, 5_000_000)], step=14)
    row2 = pub2.end_round(42, step=15, applied=True)
    assert row2["pools"] == 1
    assert row2["deltas"] == 1
    assert row2["tokens"] == 5_000_000


def test_empty_pool_id_does_not_deduplicate_distinct_pools(tmp_path):
    pub = PublicLog(tmp_path)
    pub.note_pool_losses(1, "", [(3.1, 1_000)], step=1)
    pub.note_pool_losses(1, "", [(3.3, 1_000)], step=2)
    pub.note_pool_losses(1, None, [(2.9, 1_000)], step=3)
    row = pub.end_round(1, step=4, applied=True)

    assert row["pools"] == 3
    assert row["deltas"] == 3
    assert row["tokens"] == 3_000


def test_legacy_loss_history_reconstructs_open_round_on_upgrade_restart(tmp_path):
    # Pre-3.38 loss_history.json (no pendingRounds key)
    legacy = {
        "updatedAt": "2026-12-27T12:00:00Z",
        "rounds": [
            {"t": "2026-12-27T08:00:00Z", "ts": 1000, "round": 40, "step": 100,
             "applied": True, "loss": 3.5, "lossMin": 3.4, "lossMax": 3.6,
             "deltas": 4, "tokens": 20_000_000},
        ],
        "pools": [
            # Orphaned historical pool from before last_finished round 40 -> must NOT be resurrected
            {"t": "2026-12-27T04:00:00Z", "ts": 500, "round": 39, "step": 80,
             "loss": 4.0, "n": 2, "tokens": 10_000_000},
            # Pool from already-finished round 40 -> must NOT be re-counted
            {"t": "2026-12-27T07:59:00Z", "ts": 999, "round": 40, "step": 99,
             "loss": 3.5, "n": 2, "tokens": 10_000_000},
            # Open round 41 pools completed before upgrade
            {"t": "2026-12-27T10:00:00Z", "ts": 1100, "round": 41, "step": 101,
             "loss": 3.2, "n": 1, "tokens": 5_000_000},
            {"t": "2026-12-27T11:00:00Z", "ts": 1200, "round": 41, "step": 102,
             "loss": 3.0, "n": 2, "tokens": 8_000_000},
        ],
    }
    (tmp_path / "loss_history.json").write_text(json.dumps(legacy), encoding="utf-8")

    pub = PublicLog(tmp_path)
    pub.note_pool_losses(41, "p_post_upgrade", [(2.8, 7_000_000)], step=103)
    row = pub.end_round(41, step=104, applied=True)

    assert row["round"] == 41
    assert row["pools"] == 3
    assert row["deltas"] == 4
    assert row["tokens"] == 20_000_000
    assert row["loss"] == round((3.2 * 5 + 3.0 * 8 + 2.8 * 7) / 20, 5)
    assert row["lossMin"] == 2.8
    assert row["lossMax"] == 3.2


def test_legacy_loss_history_reconstructs_when_no_finished_rounds_yet(tmp_path):
    legacy = {
        "updatedAt": "2026-12-27T12:00:00Z",
        "rounds": [],
        "pools": [
            {"t": "2026-12-27T10:00:00Z", "ts": 1100, "round": 1, "step": 1,
             "loss": 4.2, "n": 1, "tokens": 2_000_000},
            {"t": "2026-12-27T11:00:00Z", "ts": 1200, "round": 1, "step": 2,
             "loss": 4.0, "n": 2, "tokens": 4_000_000},
        ],
    }
    (tmp_path / "loss_history.json").write_text(json.dumps(legacy), encoding="utf-8")

    pub = PublicLog(tmp_path)
    row = pub.end_round(1, step=3, applied=True)
    assert row["pools"] == 2
    assert row["deltas"] == 3
    assert row["tokens"] == 6_000_000
    assert row["loss"] == round((4.2 * 2 + 4.0 * 4) / 6, 5)


def test_empty_round_behavior(tmp_path):
    pub = PublicLog(tmp_path)

    unapplied = pub.end_round(10, step=5, applied=False)
    assert unapplied["round"] == 10
    assert unapplied["applied"] is False
    for absent in ("pools", "deltas", "tokens", "loss", "lossMin", "lossMax"):
        assert absent not in unapplied
    assert pub.rounds == []

    applied = pub.end_round(11, step=6, applied=True)
    assert applied["round"] == 11
    assert applied["applied"] is True
    for absent in ("pools", "deltas", "tokens", "loss", "lossMin", "lossMax"):
        assert absent not in applied
    assert len(pub.rounds) == 1
    assert pub.rounds[0] == applied


def test_multi_round_sequence_and_concurrent_next_round_isolation(tmp_path):
    pub = PublicLog(tmp_path)

    # Round 1 completes, then round 2 starts with a pool arriving BEFORE end_round(1)
    pub.note_pool_losses(1, "r1_p1", [(3.5, 2_000_000)], step=1)
    pub.note_pool_losses(1, "r1_p2", [(3.3, 2_000_000), (3.7, 2_000_000)], step=2)
    pub.note_pool_losses(2, "r2_p1", [(2.9, 5_000_000)], step=3)
    pub.export_static()

    # Restart before either round ends
    pub = PublicLog(tmp_path)
    r1 = pub.end_round(1, step=2, applied=True)
    assert r1["pools"] == 2
    assert r1["deltas"] == 3
    assert r1["tokens"] == 6_000_000
    assert r1["lossMin"] == 3.3
    assert r1["lossMax"] == 3.7

    # Round 2's pre-rollover pool survived end_round(1) untouched
    pub.note_pool_losses(2, "r2_p2", [(2.7, 5_000_000)], step=4)
    r2 = pub.end_round(2, step=4, applied=True)
    assert r2["pools"] == 2
    assert r2["deltas"] == 2
    assert r2["tokens"] == 10_000_000
    assert r2["loss"] == 2.8

    # Restart after round 2 finished: round 3 with 0 pools must NOT inherit round 2
    pub.export_static()
    pub = PublicLog(tmp_path)
    r3 = pub.end_round(3, step=4, applied=False)
    assert "pools" not in r3
    assert len(pub.rounds) == 2

    # Abandoned round 10 gets pruned when round 11 closes
    pub.note_pool_losses(10, "r10_abandoned", [(3.9, 1_000_000)], step=5)
    pub.note_pool_losses(11, "r11_p1", [(2.5, 4_000_000)], step=6)
    r11 = pub.end_round(11, step=6, applied=True)
    assert r11["pools"] == 1
    assert r11["tokens"] == 4_000_000
    pub.export_static()
    saved = json.loads((tmp_path / "loss_history.json").read_text(encoding="utf-8"))
    assert saved["pendingRounds"] == {}


def test_large_round_exceeding_pools_deque_maxlen_survives_restart(tmp_path):
    pub1 = PublicLog(tmp_path)
    for i in range(2050):
        pub1.note_pool_losses(50, f"p{i}", [(3.0, 1_000)], step=i)
    pub1.export_static()

    pub2 = PublicLog(tmp_path)
    assert len(pub2.pools) == 2000
    for i in range(2050, 2100):
        pub2.note_pool_losses(50, f"p{i}", [(3.0, 1_000)], step=i)
    row = pub2.end_round(50, step=2100, applied=True)

    assert row["pools"] == 2100
    assert row["deltas"] == 2100
    assert row["tokens"] == 2_100_000
    assert math.isclose(row["loss"], 3.0)


def test_malformed_pending_rounds_and_ip_scrubbing_in_pool_id(tmp_path):
    bad = {
        "updatedAt": "2026-12-28T00:00:00Z",
        "rounds": [],
        "pools": [],
        "pendingRounds": {
            "1": {"pools": True, "deltas": 1, "tokens": 1000, "lossSum": 3000.0, "lossMin": 3.0, "lossMax": 3.0},
            "2": {"pools": 1, "deltas": 1, "tokens": 1000, "lossSum": 3000.0, "lossMin": 4.0, "lossMax": 2.0},
            "3": {"pools": 0, "deltas": 1, "tokens": 1000, "lossSum": 3000.0, "lossMin": 3.0, "lossMax": 3.0},
            "5": {"pools": 3, "deltas": 2, "tokens": 1000, "lossSum": 3000.0, "lossMin": 3.0, "lossMax": 3.0},
            "6": {"pools": 1, "deltas": 1, "tokens": 1, "lossSum": 1e9, "lossMin": 3.0, "lossMax": 3.0},
            "not_int": {"pools": 1, "deltas": 1, "tokens": 1000, "lossSum": 3000.0, "lossMin": 3.0, "lossMax": 3.0},
            "4": "garbage",
        },
    }
    (tmp_path / "loss_history.json").write_text(json.dumps(bad), encoding="utf-8")

    pub = PublicLog(tmp_path)
    for bad_rnd in (1, 2, 3, 5, 6):
        assert pub.end_round(bad_rnd, step=1, applied=False).get("pools") is None

    # Raw pool_id (even one embedding an IP) is hashed, never written verbatim to loss_history.json,
    # and distinct IP-containing pool_ids do not collide.
    pub.note_pool_losses(7, "pool_192.168.1.42_abc", [(3.1, 2_000)], step=1)
    pub.note_pool_losses(7, "pool_192.168.1.43_abc", [(3.2, 2_000)], step=2)
    pub.export_static()
    raw_text = (tmp_path / "loss_history.json").read_text(encoding="utf-8")
    assert "192.168.1.42" not in raw_text
    assert "192.168.1.43" not in raw_text
    row = pub.end_round(7, step=3, applied=True)
    assert row["pools"] == 2
    assert row["deltas"] == 2


def test_api_loss_history_and_server_pub_helpers(tmp_path, monkeypatch):
    from crowdgpt_server import server

    pub = PublicLog(tmp_path)
    monkeypatch.setattr(server, "PUB", pub)
    monkeypatch.setattr(server, "_persist_pool_verdicts", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_publish_round_record", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_delta_metadata", lambda path: {"loss": 3.1, "tokensProcessed": 4096})
    monkeypatch.setitem(server.round_state, "current_round", 99)
    monkeypatch.setattr(server, "global_step", 500)
    monkeypatch.setitem(server._STATUS, "dirty", False)

    # _pub_pool_result records pool and marks status dirty for debounced flush
    pool_a = {"pool_id": "p_online_a", "clients": ["c1"], "deltas": {"c1": "d1"}, "adaptive_solo": True}
    pool_b = {"pool_id": "p_online_b", "clients": ["c2", "c3"], "deltas": {"c2": "d2", "c3": "d3"}}
    server._pub_pool_result(pool_a, [("d1", 1.0)])
    assert server._STATUS["dirty"] is True
    server._pub_pool_result(pool_b, [("d2", 0.5), ("d3", 0.5)])

    # Online mode passes n_pools=0 (ready_pools is empty); round_end event should still report 2 pools
    server._pub_round_end(99, success=True, loss_rejected=False, n_pools=0)

    end_events = pub.tail(10, etype="round_end")
    assert len(end_events) == 1
    assert end_events[0]["pools"] == 2

    resp = server.api_loss_history(rounds=10, pools=10)
    assert set(resp.keys()) == {"rounds", "pools", "note"}
    assert len(resp["rounds"]) == 1
    assert resp["rounds"][0]["round"] == 99
    assert resp["rounds"][0]["pools"] == 2
    assert resp["rounds"][0]["deltas"] == 3
    assert resp["rounds"][0]["tokens"] == 4096 * 3
    assert len(resp["pools"]) == 2
