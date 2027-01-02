"""IPv6 peers are grouped by /64 for bans, quotas and the same-actor pool guard."""
from __future__ import annotations

import ast
import ipaddress
import unittest

from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))


def _load(names, ns):
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class GetSubnetTests(unittest.TestCase):
    def setUp(self):
        self.get_subnet = _load(("get_subnet",), {"ipaddress": ipaddress})["get_subnet"]

    def test_ipv4_keeps_the_24(self):
        self.assertEqual(self.get_subnet("1.2.3.4"), "1.2.3.0/24")

    def test_ipv6_groups_by_64(self):
        self.assertEqual(self.get_subnet("2001:db8::a"), "2001:db8::/64")
        self.assertEqual(self.get_subnet("2001:db8::a"), self.get_subnet("2001:db8::ffff:1"))
        self.assertNotEqual(self.get_subnet("2001:db8::a"), self.get_subnet("2001:db8:0:1::a"))

    def test_ipv4_mapped_maps_to_ipv4(self):
        self.assertEqual(self.get_subnet("::ffff:1.2.3.4"), "1.2.3.0/24")

    def test_unknown_and_garbage(self):
        self.assertEqual(self.get_subnet(""), "unknown")
        self.assertEqual(self.get_subnet("unknown"), "unknown")
        self.assertEqual(self.get_subnet("not-an-ip"), "not-an-ip")


class SameActorTests(unittest.TestCase):
    def setUp(self):
        self.hw = {}
        ns = {"ipaddress": ipaddress, "client_hardware": self.hw,
              "_user_id_from_key": lambda k: k.split(":")[1] if k.startswith("user:") else None}
        self.same = _load(("get_subnet", "_client_ip_for", "_pool_contains_same_actor"), ns)["_pool_contains_same_actor"]

    def test_two_ipv6_addresses_in_one_64_are_one_actor(self):
        pool = {"clients": ["ip:2001:db8::a"]}
        self.assertTrue(self.same(pool, "ip:2001:db8::b"))

    def test_ipv6_in_other_64_is_another_actor(self):
        pool = {"clients": ["ip:2001:db8::a"]}
        self.assertFalse(self.same(pool, "ip:2001:db8:0:1::a"))

    def test_ipv4_stays_exact(self):
        pool = {"clients": ["ip:1.2.3.4"]}
        self.assertFalse(self.same(pool, "ip:1.2.3.5"))
        self.hw["user:c:dev:z"] = {"client_ip": "1.2.3.4"}
        self.assertTrue(self.same(pool, "user:c:dev:z"))

    def test_logged_in_ipv6_uses_hardware_ip(self):
        self.hw["user:a:dev:x"] = {"client_ip": "2001:db8::1"}
        self.hw["user:b:dev:y"] = {"client_ip": "2001:db8::2"}
        self.assertTrue(self.same({"clients": ["user:a:dev:x"]}, "user:b:dev:y"))


if __name__ == "__main__":
    unittest.main()
