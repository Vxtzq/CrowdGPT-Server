"""Field-name filtering regressions for public_log.PublicLog.event."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from public_log import PublicLog, _is_bad_key, _scrub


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

    def test_ipv6_scrubs_loopback_and_mapped_without_corrupting_timestamps(self):
        self.assertEqual(_scrub("peer ::1 joined"), "peer [ip] joined")
        self.assertEqual(_scrub("ip:2001:db8::1"), "ip:[ip]")
        self.assertEqual(_scrub("ip:::1"), "ip:[ip]")
        self.assertEqual(_scrub("peer:fe80::1"), "peer:[ip]")
        self.assertEqual(_scrub("ip:::ffff:192.0.2.1"), "ip:[ip]")
        self.assertEqual(_scrub("addr ::ffff:192.0.2.1"), "addr [ip]")
        self.assertEqual(_scrub("fe80::1%eth0."), "[ip].")
        self.assertEqual(_scrub("2001:db8::/32 subnet"), "[ip] subnet")
        self.assertEqual(_scrub("2001:0db8:85a3:0000:0000:8a2e:0370:7334"), "[ip]")
        self.assertEqual(_scrub("[::1]:8080"), "[[ip]]:8080")
        self.assertEqual(_scrub("started at 12:34:56 UTC"), "started at 12:34:56 UTC")
        self.assertEqual(_scrub("2026-12-23T12:34:56Z"), "2026-12-23T12:34:56Z")
        self.assertEqual(_scrub("foo::bar"), "foo::bar")
        self.assertEqual(_scrub("1:2:3:4:5:6:7:8:9"), "1:2:3:4:5:6:7:8:9")

    def test_concurrent_atomic_write_and_export_static_use_unique_temp_files(self):
        import os
        import threading
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "public_log.json"
            seen_tmps = []
            real_replace = os.replace

            def _spy_replace(src, dst):
                seen_tmps.append(Path(src).name)
                return real_replace(src, dst)

            with mock.patch("public_log.os.replace", side_effect=_spy_replace):
                if os.name != "nt":
                    errors = []
                    barrier = threading.Barrier(8)

                    def worker(idx: int):
                        try:
                            barrier.wait(timeout=5.0)
                            for j in range(10):
                                PublicLog._atomic_write(target, f'{{"w":{idx},"j":{j}}}')
                        except BaseException as exc:
                            errors.append(exc)

                    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=10.0)
                    self.assertEqual(errors, [])
                    self.assertEqual(len(seen_tmps), 80)
                else:
                    for i in range(8):
                        PublicLog._atomic_write(target, f'{{"i":{i}}}')
                    self.assertEqual(len(seen_tmps), 8)

                self.assertEqual(len(set(seen_tmps)), len(seen_tmps))
                self.assertNotIn("public_log.json.tmp", seen_tmps)

            pub = PublicLog(tmp)
            pub.event("round_start", round=1)
            pub.export_static()
            self.assertTrue(pub.public_file.exists())
            self.assertTrue(pub.loss_file.exists())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
