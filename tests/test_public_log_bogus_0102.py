"""Only the single bogus 0.10203 pool is dropped; normal solo pools stay."""
import json
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server.public_log import PublicLog


class PublicLogBogus0102(unittest.TestCase):
    def test_load_drops_only_the_single_bogus_pool(self):
        bad_tokens = 4_857_856
        good_solo_tokens = 1_000
        duo_tokens = 2_000
        total_tokens = bad_tokens + good_solo_tokens + duo_tokens
        total_loss_sum = 0.10203 * bad_tokens + 2.59 * duo_tokens + 2.8 * good_solo_tokens
        round_loss = round(total_loss_sum / total_tokens, 5)
        loss = {
            "rounds": [
                {"round": 83, "step": 12000, "applied": True,
                 "loss": 2.4, "lossMin": 2.3, "lossMax": 2.5,
                 "pools": 1, "deltas": 2, "tokens": 1000},
                {"round": 84, "step": 12535, "applied": True,
                 "loss": round_loss, "lossMin": 0.10203, "lossMax": 2.8,
                 "pools": 3, "deltas": 4, "tokens": total_tokens},
            ],
            "pools": [
                {"round": 84, "step": 12534, "loss": 0.10203, "n": 1, "tokens": bad_tokens},
                {"round": 84, "step": 12535, "loss": 2.59, "n": 2, "tokens": duo_tokens},
                {"round": 84, "step": 12536, "loss": 2.8, "n": 1, "tokens": good_solo_tokens},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "loss_history.json").write_text(json.dumps(loss), encoding="utf-8")
            pub = PublicLog(td)
            self.assertEqual(len(pub.pools), 2)
            self.assertFalse(any(p.get("step") == 12534 for p in pub.pools))
            self.assertTrue(any(p.get("step") == 12536 for p in pub.pools))
            row = next(r for r in pub.rounds if r.get("round") == 84)
            expected = round((round_loss * total_tokens - 0.10203 * bad_tokens)
                             / (total_tokens - bad_tokens), 5)
            self.assertEqual(row["pools"], 2)
            self.assertEqual(row["deltas"], 3)
            self.assertEqual(row["tokens"], total_tokens - bad_tokens)
            self.assertAlmostEqual(row["loss"], expected, places=5)
            self.assertAlmostEqual(row["lossMin"], 2.59, places=5)
            self.assertAlmostEqual(row["lossMax"], 2.8, places=5)
            old = next(r for r in pub.rounds if r.get("round") == 83)
            self.assertEqual(old["loss"], 2.4)
            self.assertEqual(old["tokens"], 1000)

    def test_live_solo_pool_is_still_recorded(self):
        with tempfile.TemporaryDirectory() as td:
            pub = PublicLog(td)
            pub.note_pool_losses(90, "power-solo", [(2.7, 1000)], 13000)
            self.assertEqual(len(pub.pools), 1)
            row = pub.end_round(90, 13001, True)
            self.assertEqual(row["pools"], 1)
            self.assertEqual(row["deltas"], 1)
            self.assertAlmostEqual(row["loss"], 2.7, places=5)


if __name__ == "__main__":
    unittest.main()
