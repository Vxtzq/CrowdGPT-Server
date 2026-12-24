"""Hourly rates are counts by submission time and verdict time, not live GPU telemetry."""
from unittest.mock import patch

from crowdgpt_server.public_log import PublicLog


def test_one_result_and_fixed_window_boundaries(tmp_path):
    pub = PublicLog(tmp_path)
    with patch("crowdgpt_server.public_log.time.time", return_value=10000):
        pub.event("submission", workIds=8192, tokens="sensitive", client_key="private")
        assert pub.hourly_throughput() == {"asOf": 10000, "windowSeconds": 3600,
                                           "submittedTokens": 8192, "checkedTokens": 0}
        assert set(pub.tail(1)[0]) == {"t", "ts", "type", "workIds"}
    with patch("crowdgpt_server.public_log.time.time", return_value=10001):
        pub.event("submission", workIds=8192)
        pub.event("pool_passed", workIds=16384)
        pub.event("aggregation", workIds=16384)
    with patch("crowdgpt_server.public_log.time.time", return_value=13600):
        snap = pub.hourly_throughput()
        assert (snap["submittedTokens"], snap["checkedTokens"]) == (8192, 16384)
    with patch("crowdgpt_server.public_log.time.time", return_value=13601):
        assert pub.hourly_throughput()["checkedTokens"] == 0


def test_restart_including_rotated_file_and_short_public_tail(tmp_path):
    pub = PublicLog(tmp_path, max_events_mem=1, rotate_bytes=1)
    pub.event("submission", workIds=11)
    pub.event("submission", workIds=15)
    reloaded = PublicLog(tmp_path, max_events_mem=1)
    assert len(reloaded.tail(10)) == 1
    assert reloaded.hourly_throughput()["submittedTokens"] == 26


def test_unknown_counts_are_not_partial_rates(tmp_path):
    pub = PublicLog(tmp_path)
    pub.event("submission", workIds="invalid")
    pub.event("submission", workIds=100)
    pub.event("pool_discarded")
    assert pub.hourly_throughput()["submittedTokens"] is None
    assert pub.hourly_throughput()["checkedTokens"] == 0
    assert "workIds" not in pub.tail(10)[0]
    pub.event("pool_passed")  # pre-upgrade
    assert pub.hourly_throughput()["checkedTokens"] is None


def test_counts_all_survivors_even_when_one_has_no_loss(tmp_path, monkeypatch):
    from crowdgpt_server import server
    pub = PublicLog(tmp_path)
    monkeypatch.setattr(server, "PUB", pub)
    monkeypatch.setattr(server, "_persist_pool_verdicts", lambda *a: None)
    monkeypatch.setattr(server, "_delta_metadata", lambda path: {"loss": 3.2 if path == "a" else None,
                                                               "tokensProcessed": 8192})
    pool = {"pool_id": "p", "clients": ["a", "b"], "deltas": {"a": "a", "b": "b"}}
    server._pub_pool_result(pool, [("a", 0.5), ("b", 0.5)])
    assert pub.hourly_throughput()["checkedTokens"] == 16384
    assert pub.pools[-1]["tokens"] == 8192
    assert pub.tail(1)[0]["workIds"] == 16384
