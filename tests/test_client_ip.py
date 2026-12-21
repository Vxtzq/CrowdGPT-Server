"""Forwarding headers are believed only from a trusted proxy; anyone else could forge them."""
import ipaddress
import unittest
from types import SimpleNamespace
from unittest import mock

from crowdgpt_server import client_ip
from crowdgpt_server.client_ip import get_client_ip, parse_cidrs, peer_in_trusted


def _request(peer, headers=None):
    return SimpleNamespace(client=SimpleNamespace(host=peer) if peer else None, headers=headers or {})


class ParseTest(unittest.TestCase):
    def test_skips_blanks_and_garbage(self):
        self.assertEqual(parse_cidrs(" 127.0.0.1/32, ,nope, 10.0.0.0/8"),
                         [ipaddress.ip_network("127.0.0.1/32"), ipaddress.ip_network("10.0.0.0/8")])
        self.assertEqual(parse_cidrs(None), [])


class ClientIpTest(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(client_ip, "TRUSTED_PROXY_NETS", [ipaddress.ip_network("127.0.0.1/32")])
        p.start(); self.addCleanup(p.stop)

    def test_forged_headers_from_untrusted_peer_are_ignored(self):
        req = _request("203.0.113.5", {"cf-connecting-ip": "10.0.0.1", "x-forwarded-for": "10.0.0.2"})
        self.assertFalse(peer_in_trusted(req))
        self.assertEqual(get_client_ip(req), "203.0.113.5")

    def test_cloudflare_header_from_trusted_proxy_wins(self):
        req = _request("127.0.0.1", {"cf-connecting-ip": " 198.51.100.9 ", "x-forwarded-for": "198.51.100.7"})
        self.assertEqual(get_client_ip(req), "198.51.100.9")

    def test_forwarded_for_skips_trusted_hops(self):
        req = _request("127.0.0.1", {"x-forwarded-for": "198.51.100.7, 127.0.0.1"})
        self.assertEqual(get_client_ip(req), "198.51.100.7")

    def test_no_trusted_proxy_means_socket_address(self):
        with mock.patch.object(client_ip, "TRUSTED_PROXY_NETS", []):
            self.assertEqual(get_client_ip(_request("127.0.0.1", {"cf-connecting-ip": "10.0.0.1"})), "127.0.0.1")

    def test_no_peer(self):
        self.assertEqual(get_client_ip(_request(None)), "unknown")
        self.assertFalse(peer_in_trusted(_request(None)))


if __name__ == "__main__":
    unittest.main()
