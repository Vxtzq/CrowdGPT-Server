"""Public loss_history excludes solo pools and recomputes old rounds."""
import json
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server.public_log import PublicLog


class PublicLossSoloFilter(unittest.TestCase):
    def test_solo_pool_is_ignored_live(self):
        with tempfile.TemporaryDirectory() as td:
            pub = PublicLog(td)
            pub.note_pool_losses(84, "solo", [(0.10203, 4_857_856)], 12534)
            self.assertEqual(len(pub.pools), 0)
            self.assertNotIn(84, pub._pending_rounds)
            pub.note_pool_losses(84, "duo", [(2.6, 1000), (2.7, 1000)], 12535)
            self.assertEqual(len(pub.pools), 1)
            row = pub.end_round(84, 12536, True)
            self.assertEqual(row["pools"], 1)
            self.assertEqual(row["deltas"], 2)
            self.assertAlmostEqual(row["loss"], 2.65, places=4)
            self.assertAlmostEqual(row["lossMin"], 2.6, places=4)

    def test_loaded_round_is_recomputed_without_solos(self):
        with tempfile.TemporaryDirectory() as td:
            loss = {
                "rounds": [{
                    "round": 84, "step": 1, "applied": True,
                    "loss": 2.5, "lossMin": 0.10203, "lossMax": 2.7,
                    "pools": 3, "deltas": 5, "tokens": 6000,
                }],
                "pools": [
                    {"round": 84, "loss": 0.10203, "n": 1, "tokens": 2000, "lossMin": 0.10203, "lossMax": 0.10203},
                    {"round": 84, "loss": 2.6, "n": 2, "tokens": 2000, "lossMin": 2.5, "lossMax": 2.7},
                    {"round": 84, "loss": 2.7, "n": 2, "tokens": 2000, "lossMin": 2.6, "lossMax": 2.8},
                ],
            }
            (Path(td) / "loss_history.json").write_text(json.dumps(loss), encoding="utf-8")
            pub = PublicLog(td)
            self.assertEqual(len(pub.pools), 2)
            row = next(r for r in pub.rounds if r.get("round") == 84)
            self.assertEqual(row["pools"], 2)
            self.assertEqual(row["deltas"], 4)
            self.assertEqual(row["tokens"], 4000)
            self.assertAlmostEqual(row["loss"], 2.65, places=4)
            self.assertAlmostEqual(row["lossMin"], 2.5, places=4)
            self.assertAlmostEqual(row["lossMax"], 2.8, places=4)


if __name__ == "__main__":
    unittest.main()
