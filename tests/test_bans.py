"""Account and client bans: permanent (until 0/None) or until a time, dropped once expired."""
import unittest
from unittest import mock

from crowdgpt_server import bans


class BansTest(unittest.TestCase):
    def setUp(self):
        for d in (bans.banned_users, bans.banned_client_keys):
            p = mock.patch.dict(d, clear=True); p.start(); self.addCleanup(p.stop)

    def test_user_bans(self):
        bans.banned_users.update({"forever": {"until": 0}, "later": {"until": 2e9}, "gone": {"until": 1.0}})
        self.assertTrue(bans.is_user_banned("forever"))
        self.assertTrue(bans.is_user_banned("later"))
        self.assertFalse(bans.is_user_banned("gone"))
        self.assertNotIn("gone", bans.banned_users)
        self.assertFalse(bans.is_user_banned("nobody"))

    def test_client_bans(self):
        bans.banned_client_keys.update({"forever": 0, "later": 2e9, "gone": 1.0})
        self.assertTrue(bans.is_client_banned("forever"))
        self.assertTrue(bans.is_client_banned("later"))
        self.assertFalse(bans.is_client_banned("gone"))
        self.assertNotIn("gone", bans.banned_client_keys)

    def test_expire_drops_only_past_bans(self):
        bans.banned_users.update({"old": {"until": 1.0}, "live": {"until": None}, "later": {"until": 20.0}})
        bans.banned_client_keys.update({"old": 1.0, "live": 0, "later": 20.0})
        bans.expire(now=10.0)
        self.assertEqual(set(bans.banned_users), {"live", "later"})
        self.assertEqual(set(bans.banned_client_keys), {"live", "later"})


if __name__ == "__main__":
    unittest.main()
