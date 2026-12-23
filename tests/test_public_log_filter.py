"""Field-name filtering regressions for public_log.PublicLog.event."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from public_log import PublicLog, _is_bad_key


class PublicLogKeyFilterTest(unittest.TestCase):
    def test_benign_words_containing_ip_are_preserved(self):
        self.assertFalse(_is_bad_key(""))
        for benign in ("clipped", "CLIPPED", "clip1", "skipped", "skip2", "zip0", "fp16_clipped", "unclipped_norm"):
            with self.subTest(key=benign):
                self.assertFalse(_is_bad_key(benign), f"expected {benign!r} to be allowed")

        with tempfile.TemporaryDirectory() as tmp:
            pub = PublicLog(tmp)
            pub.event(
                "aggregation",
                clipped=3,
                skipped=1,
                isClipped=True,
                unclipped_norm=12.5,
                CLIPPED=2,
                zip_bytes=64,
                user="alice",
            )
            ev = pub.tail(1)[0]
            self.assertEqual(ev["clipped"], 3)
            self.assertEqual(ev["skipped"], 1)
            self.assertTrue(ev["isClipped"])
            self.assertEqual(ev["unclipped_norm"], 12.5)
            self.assertEqual(ev["CLIPPED"], 2)
            self.assertEqual(ev["zip_bytes"], 64)
            self.assertEqual(ev["user"], "alice")

    def test_sensitive_ip_and_secret_keys_remain_dropped(self):
        sensitive_keys = [
            "ip",
            "IP",
            "ips",
            "IPs",
            "ipv4",
            "IPv4",
            "IPv4addr",
            "ipv4addr",
            "remoteipv4",
            "PEERIPV4",
            "IPv4s",
            "ipv4s",
            "ipv6",
            "IPv6",
            "IPv6addr",
            "ipv6addr",
            "remoteipv6",
            "PEERIPV6",
            "IPv6s",
            "ipv6s",
            "IPV4",
            "PEER_IPS",
            "ip1",
            "ip2",
            "peerIp1",
            "peer_ip1",
            "v4ip",
            "ipaddr",
            "ipaddress",
            "peer_ip",
            "remoteIp",
            "remoteIP",
            "remoteIPs",
            "remoteIPv4Addr",
            "ipAddress",
            "IPAddress",
            "srcIpv6",
            "ip_hash",
            "client",
            "clients",
            "client_key",
            "client_ip",
            "token",
            "tokens",
            "auth_token",
            "secret",
            "api_key",
            "pubkey",
            "email",
            "password",
            "subnet",
        ]
        for key in sensitive_keys:
            with self.subTest(key=key):
                self.assertTrue(_is_bad_key(key), f"expected {key!r} to be filtered")

        with tempfile.TemporaryDirectory() as tmp:
            pub = PublicLog(tmp)
            pub.event(
                "aggregation",
                clipped=4,
                ip="1.2.3.4",
                remoteIp="5.6.7.8",
                remoteIPs="9.9.9.9",
                IPv4="10.0.0.1",
                tokens="sensitive",
                client="raw",
                client_key="private",
            )
            ev = pub.tail(1)[0]
            self.assertEqual(set(ev), {"t", "ts", "type", "clipped"})
            self.assertEqual(ev["clipped"], 4)


if __name__ == "__main__":
    unittest.main()
