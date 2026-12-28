"""Peer scheduling, independent verification and crash-safe queue handoff."""
import logging
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from crowdgpt_server import peer_tasks as peers
from crowdgpt_server.orchestrator import StateStore
from crowdgpt_server.orchestrator.scheduling import SchedulingService
from crowdgpt_server.orchestrator.submission import SubmissionService
from crowdgpt_server.orchestrator.leaderboard import LeaderboardService
from crowdgpt_server.orchestrator.verification import VerificationService


class PeerTasksTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        store = StateStore(self.root / "test.sqlite")
        self.addCleanup(store.close)
        self.db = SchedulingService(store)
        self.submissions = SubmissionService(store)
        self.board = LeaderboardService(store)
        self.verification = VerificationService(store)
        pid = "p_async1_abc"
        self.db.create_pool(pid, 9, "a", status="peer_starting")
        self.db.activate_pool(pid, task_id="task1")
        self.p = dict(pool_id=pid, clients=["a", "b"], status="training", deltas={}, round=9,
                      pinned_hf=dict(repo="local/repo", step=15), weight_step=15,
                      async_peer=dict(mode="shadow", trainer="a", required=2),
                      chunk_idx=42, target_steps=250, activated_at=time.time(),
                      network_tags=["net-a", "net-b"], target_autocast="bf16")
        self.s = SimpleNamespace(
            ASYNC_PEERS=("shadow", {"a", "b", "c", "d"}, 4), MODEL_VERSION="v1.7",
            HF_ENABLED=True, HF_REPO_ID="local/repo", CROWDGPT_AGG_MODE="online",
            global_step=16, CROWDGPT_MAX_STALE_STEPS=10, round_state={"current_round": 9},
            CROSS_CHECK={"TARGET_BATCH_SIZE": 2}, pools={pid: self.p}, client_pool_map={"a": "another"},
            ORCH=SimpleNamespace(scheduling=self.db), log=logging.getLogger(__name__),
            pool_lock=threading.RLock(), _cross_check_lock=threading.Lock(),
            _user_id_from_key=lambda x: x.split(":")[0], _pool_deadline=lambda p, now: now+3000,
            _pool_network_tag=lambda pid, ip: ip, _client_ip_for=lambda k: "net-"+k,
            _hw_signature=lambda k: ("ROCM", 2, "bf16"), _rescue_seat_fits=Mock(return_value=True),
            _cross_check_cohort=Mock(side_effect=lambda paths, n: (paths, [0.5, 0.5], [], [])),
            _cross_check_path=lambda: "legacy", MODEL_SIZE=2, _mem_guard=Mock(return_value=True),
            _pool_delta_stats=Mock(return_value={"tokens": 4096000, "optimizerSteps": 32}),
            _protect_agg_deltas=Mock(), _online_agg_queue=[], _persist_pool_removed=Mock(),
            _persist_rescue=Mock(return_value=True), _pub_pool_result=Mock(), _note_pool_end=Mock(),
            _drain_online_agg_queue=Mock())

    def upload(self, k):
        f = self.root / k
        f.write_bytes(b"fixture")
        self.submissions.record_submission(client_key=k, round_no=9, content_sha256=k, status="peer_pending",
                                           pool_id=self.p["pool_id"], delta_path=str(f), tokens=2048000,
                                           user_uuid=k)
        self.p["deltas"][k] = str(f)
        return str(f)

    def planning_case(self):
        s = self.s
        s._pool_target_autocast = lambda p: "bf16"
        s._pool_target_optimizer = lambda p: "adamw8bit"
        s._pool_target_deltanet_kernel = lambda p, ac: "fla"
        s._measured_tok_s = lambda hw, ac: hw.get("tok_s_" + ac)
        s.MATCHMAKING = {"POOL_COMPLETE_S": 4500, "RESCUE_DL_MARGIN_S": 300}
        s.CROSS_CHECK.update(TARGET_LOCAL_STEPS=500, TARGET_ACCUM_STEPS=8)
        s.MODEL_CONFIG = {"maxSeqLen": 4096}
        s.ROUND_END_MARGIN_S, s.ROUND_END_MIN_TRAIN_S = 300, 600
        s._round_time_left_s = lambda: 7200
        s.client_hardware = {k: dict(peer_opt_in_round=9, last_seen=1000, tok_s_bf16=rate)
                             for k, rate in [("c", 6000), ("d", 1000)]}
        s.client_pool_map = {"d": "wait"}
        s.pools["wait"] = dict(status="forming", clients=["d"], round=9, pool_id="wait")
        probe = dict(self.p, clients=["c"], hardware_sig=s._hw_signature("c"))
        return lambda: peers._plan(s, probe, 1000, self.p["pinned_hf"])

    @patch.object(peers, "_eligible", return_value=True)
    def test_budget_tracks_slowest_participant_and_time_until_available(self, eligible):
        plan = self.planning_case()
        self.assertEqual(plan(), ("d", 376))
        s = self.s
        s.pools["wait"].update(status="training", activated_at=1000-71, target_steps=16,
                               target_autocast="bf16", deltas={})
        self.assertEqual(plan(), ("d", 360))
        s.pools["wait"]["target_steps"] = 500
        self.assertIsNone(plan())
        s.pools["wait"]["status"] = "forming"
        s.client_hardware["c"]["tok_s_bf16"] = 500
        self.assertEqual(plan(), ("d", 184))
        s._round_time_left_s = lambda: 900
        self.assertIsNone(plan())

    @patch.object(peers, "_eligible", return_value=True)
    def test_no_optimistic_ticket_for_missing_busy_or_incompatible_peer(self, eligible):
        plan = self.planning_case()
        s = self.s
        for change in (dict(last_seen=900), dict(peer_opt_in_round=8), dict(tok_s_bf16=None),
                       dict(tok_s_bf16=10)):
            with self.subTest(change=change), patch.dict(s.client_hardware["d"], change):
                self.assertIsNone(plan())
        with patch.dict(self.p, _peer_hint="d"):
            self.assertIsNone(plan())
        with patch.object(s, "_client_ip_for", return_value="same-network"):
            self.assertIsNone(plan())
        s._rescue_seat_fits.return_value = False
        self.assertIsNone(plan())
        s._persist_pool_created = Mock()
        self.assertIsNone(peers._start(s, "c", 1000, self.p["pinned_hf"]))
        s._persist_pool_created.assert_not_called()

    @patch.object(peers, "_allowed", return_value=True)
    @patch.object(peers, "_join")
    def test_waiting_member_finishes_uploaded_task_before_other_work(self, join, allowed):
        self.planning_case()
        s = self.s
        self.p.update(created_at=1, clients=["a"], network_tags=["net-a"])
        uploaded = dict(self.p, pool_id="done", created_at=2, deltas={"a": "path"})
        s.pools["done"] = uploaded
        s._take_rescue_seat = Mock()
        join.side_effect = ValueError("persistence failure")
        with self.assertRaises(ValueError):
            peers.select(s, "d", {}, True)
        self.assertIn("wait", s.pools)
        join.side_effect = None
        self.assertIs(peers.select(s, "d", {}, True), join.return_value)
        self.assertIs(join.call_args.args[1], uploaded)
        self.assertNotIn("wait", s.pools)
        s._persist_pool_removed.assert_called_once_with("wait")
        s._take_rescue_seat.assert_not_called()

    def test_explicit_closed_group_only(self):
        self.assertEqual(peers.settings({})[0], "off")
        env = dict(CROWDGPT_ASYNC_PEER_MODE="apply", CROWDGPT_ASYNC_PEER_USERS="a,b")
        self.assertEqual(peers.settings(env), ("apply", {"a", "b"}, 8))
        for bad in ("a", "*,b", "a,a", ""):
            self.assertEqual(peers.settings(dict(env, CROWDGPT_ASYNC_PEER_USERS=bad))[0], "off")
        for cap in ("", "NaN", "0", "65", "-1"):
            self.assertEqual(peers.settings(dict(env, CROWDGPT_ASYNC_PEER_LIMIT=cap))[0], "off")

    @patch.object(peers, "_allowed", return_value=True)
    @patch.object(peers, "_start")
    def test_partial_checkpoint_keeps_normal_scheduler_before_activation(self, start, allowed):
        self.s.pools = {}
        self.s._take_rescue_seat = Mock(return_value=None)
        pin = dict(source="huggingface", format="bf16", step=15, revision="a"*40, repo="local/repo",
                   files={"model": dict(size=1, sha256="1"*64), "engram": dict(size=1, sha256=None)})
        self.s._build_hf_weights_metadata = Mock(return_value=pin)
        self.assertIsNone(peers.select(self.s, "c", {}, True))
        start.assert_not_called()
        pin["files"]["engram"]["sha256"] = "2"*64
        self.assertIs(peers.select(self.s, "c", {}, True), start.return_value)
        start.assert_called_once()

    def test_no_second_watchdog_result_for_single_unverified_upload(self):
        self.upload("a")
        self.p.update(status="completing", closed_by="round_end")
        peers.finish(self.s, self.p)
        self.assertEqual(self.p["outcome"], "discarded")
        self.s._note_pool_end.assert_not_called()
        self.assertEqual(self.db.load_aggregation_queue(), [])

    def test_pending_pool_not_solo_and_no_self_verification(self):
        self.p["clients"].remove("b")
        self.upload("a")
        self.assertFalse(peers.ready(self.s, self.p))
        for candidate in ("a", "a:device2", "b"):
            self.assertFalse(peers._fits(self.s, self.p, candidate, time.time()))
        self.s._rescue_seat_fits.assert_not_called()
        self.assertTrue(peers._fits(self.s, self.p, "c", time.time()))
        self.s._rescue_seat_fits.return_value = False
        self.assertFalse(peers._fits(self.s, self.p, "c", time.time()))
        self.s._hw_signature = lambda k: ("ROCM", 2, "fp32")
        self.s._rescue_seat_fits.return_value = True
        self.assertFalse(peers._fits(self.s, self.p, "c", time.time()))

    def test_late_join_budget_uses_published_weights_even_if_activation_was_recent(self):
        self.p["clients"].remove("b")
        self.p["base_step"] = self.s.global_step
        self.s.global_step = 21
        self.s._rescue_seat_fits.side_effect = lambda pool, *_: (
            self.s.global_step - pool["base_step"] <= self.s.CROWDGPT_MAX_STALE_STEPS // 2)
        self.assertFalse(peers._fits(self.s, self.p, "c", time.time()))
        self.assertEqual(self.p["base_step"], 16)
        self.s.global_step = 20
        self.assertTrue(peers._fits(self.s, self.p, "c", time.time()))

    def test_shadow_never_enters_credit_or_queue(self):
        self.upload("a")
        self.upload("b")
        self.assertTrue(peers.ready(self.s, self.p))
        peers.finish(self.s, self.p)
        self.assertEqual(self.p["outcome"], "complete")
        self.assertEqual(self.db.load_aggregation_queue(), [])
        self.assertEqual({q.status for q in self.submissions.load_submissions()}, {"unverified"})
        self.assertEqual(self.board.verified()["totals"]["submissions"], 0)
        self.s._pub_pool_result.assert_not_called()
        self.s._drain_online_agg_queue.assert_not_called()
        self.assertEqual(self.s.client_pool_map["a"], "another")
        self.assertFalse((self.root / "a").exists())

    def test_temporary_memory_pressure_retries_without_requesting_a_third_client(self):
        self.upload("a")
        self.upload("b")
        self.s._mem_guard.side_effect = [False, True]
        self.assertTrue(peers.ready(self.s, self.p))
        with self.assertLogs(self.s.log, level="ERROR"):
            peers.finish(self.s, self.p)
        self.assertEqual(self.p["status"], "training")
        self.assertEqual(self.p["async_peer"]["required"], 2)
        self.assertEqual({q.status for q in self.submissions.load_submissions()}, {"peer_pending"})
        self.s._cross_check_cohort.assert_not_called()
        self.assertTrue(peers.ready(self.s, self.p))
        peers.finish(self.s, self.p)
        self.assertEqual(self.p["outcome"], "complete")
        self.s._cross_check_cohort.assert_called_once()

    def test_stale_pair_or_timeout_closes_without_credit(self):
        self.upload("a")
        self.s.global_step = 30
        self.assertTrue(peers.ready(self.s, self.p))
        peers.finish(self.s, self.p)
        self.assertEqual(self.p["outcome"], "discarded")
        self.assertEqual([(v.verdict, v.reason) for v in self.verification.all()],
                         [("unverified", "async_unverified")])
        self.assertEqual(self.verification.verified_count_for_user("a"), 0)
        self.s._cross_check_cohort.assert_not_called()
        self.assertEqual(self.db.load_aggregation_queue(), [])

    @patch.object(peers, "_credit")
    def test_disagreement_rechecks_both_and_queues_one_agreeing_pair_once(self, credit):
        self.s.ASYNC_PEERS = ("apply", {"a", "b", "c"}, 4)
        self.p["async_peer"]["mode"] = "apply"
        a, b = self.upload("a"), self.upload("b")
        self.s._cross_check_cohort.side_effect = lambda paths, n: (
            ([], [], [], paths) if b in paths else (paths, [0.5, 0.5], [], []))
        self.assertTrue(peers.ready(self.s, self.p))
        peers.finish(self.s, self.p)
        self.assertEqual(self.p["async_peer"]["required"], 3)
        self.assertEqual(self.p["status"], "training")
        self.assertFalse(peers.ready(self.s, self.p))
        self.assertEqual(self.db.load_aggregation_queue(), [])
        credit.assert_not_called()
        self.p["clients"].append("c")
        c = self.upload("c")
        self.assertTrue(peers.ready(self.s, self.p))
        peers.finish(self.s, self.p)
        peers.finish(self.s, self.p)
        credit.assert_called_once()
        self.assertEqual([self.verification.verified_count_for_user(k) for k in ("a", "b", "c")], [1, 0, 1])
        self.assertEqual({q.client_key for q in self.submissions.load_submissions() if q.status == "accepted"},
                         {"a", "c"})
        self.assertEqual(len(self.s._online_agg_queue), 1)
        self.assertEqual(self.db.load_aggregation_queue()[0]["deltas"], [[a, 0.5], [c, 0.5]])
        self.assertEqual(self.db.load_aggregation_queue()[0]["weight_step"], 15)
        self.assertFalse(Path(b).exists())
        self.s._drain_online_agg_queue.assert_called_once()

    def test_ambiguous_third_or_bad_geometry_never_passes(self):
        self.p["clients"].append("c")
        for k in self.p["clients"]:
            self.upload(k)
        self.p["async_peer"]["required"] = 3
        self.assertFalse(peers._verify(self.s, self.p))
        self.s._cross_check_path = lambda: "objective"
        self.s._legacy_cross_check_cohort = lambda paths, n: ([], [], [], paths)
        self.assertFalse(peers._verify(self.s, self.p))

    def test_failed_sqlite_enqueue_rolls_back_and_replay_cannot_duplicate(self):
        pid = self.p["pool_id"]
        a, b = self.upload("a"), self.upload("b")
        entry = dict(pool_id=pid, deltas=[[a, 0.5], [b, 0.5]])
        with self.assertRaises(ValueError):
            self.db.finish_peer_pool(pid, dict(entry, deltas=[[a, 0.5], [a, 0.5]]))
        with self.assertRaises(ValueError):
            self.db.finish_peer_pool(pid, dict(entry, invalid=float("nan")))
        self.assertEqual(self.db.get_pool(pid).status, "peer_training")
        self.assertEqual(self.verification.all(), [])
        self.assertEqual({q.status for q in self.submissions.load_submissions()}, {"peer_pending"})
        self.assertEqual(self.db.load_pools(statuses=["forming", "training"]), [])
        self.assertEqual(self.board.verified()["totals"]["submissions"], 0)
        self.db.finish_peer_pool(pid, entry)
        with self.assertRaises(ValueError):
            self.db.finish_peer_pool(pid, entry)
        self.assertEqual(len(self.db.load_aggregation_queue()), 1)
        self.assertEqual(self.board.verified()["totals"]["submissions"], 2)
        self.assertEqual(self.db.get_pool(pid).status, "completing")
        self.assertEqual(len(self.verification.all()), 2)
        for k in ("a", "b"):
            self.assertEqual(self.verification.verified_count_for_user(k), 1)
