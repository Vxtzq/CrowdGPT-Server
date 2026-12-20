"""CORS: any site may read the public API, but never with the visitor's cookies.

The coordinator authenticates with `Authorization: Bearer`, so no route needs credentialed
cross-origin requests. With `allow_credentials=True` and `allow_origins=["*"]`, Starlette
answers a request that carries a cookie with that site's own origin and
`Access-Control-Allow-Credentials: true`, which would hand any cookie-based auth added later
to every website.
"""
import unittest

try:  # the CI job is standard-library only
    import torch  # noqa: F401
    from crowdgpt_server import server
    from starlette.testclient import TestClient
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch, httpx and server: {_missing}")

OTHER_SITE = "https://other-site.example"


class CorsPolicy(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)   # no `with`: startup (model load) does not run

    def test_a_request_with_cookies_from_another_site_is_not_given_credentials(self):
        r = self.client.get("/health", headers={"Origin": OTHER_SITE, "Cookie": "session=abc"})
        self.assertEqual(r.status_code, 200)
        self.assertNotEqual(r.headers.get("access-control-allow-credentials"), "true")
        self.assertNotEqual(r.headers.get("access-control-allow-origin"), OTHER_SITE)

    def test_the_public_api_stays_readable_from_any_site(self):
        r = self.client.get("/health", headers={"Origin": OTHER_SITE})
        self.assertEqual(r.headers.get("access-control-allow-origin"), "*")

    def test_a_bearer_request_from_another_site_still_passes_preflight(self):
        r = self.client.options("/auth/me", headers={
            "Origin": OTHER_SITE, "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("authorization", r.headers.get("access-control-allow-headers", "").lower())
        self.assertEqual(r.headers.get("access-control-allow-origin"), "*")


if __name__ == "__main__":
    unittest.main()
