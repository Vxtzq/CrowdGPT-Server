"""The access log must not keep the admin secret or a candidate token.

`?secret=` still works for old scripts and bookmarks (the header is the supported form), and
uvicorn's access log is on by default, so every such call used to write the secret to the log.
"""
import logging
import unittest

try:  # the CI job is standard-library only
    import torch  # noqa: F401
    from crowdgpt_server import server  # noqa: F401  (installs the filter)
    import uvicorn.config
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch, uvicorn and server: {_missing}")


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(); self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _access(path):
    """Log one request the way uvicorn's h11/httptools protocols do."""
    logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "203.0.113.5:40000", "GET", path, "1.1", 200)


class AccessLogRedaction(unittest.TestCase):
    def setUp(self):
        uvicorn.config.Config(app=server.app, log_config=uvicorn.config.LOGGING_CONFIG)   # what uvicorn.run() configures
        self.capture = _Capture()
        logger = logging.getLogger("uvicorn.access")
        logger.addHandler(self.capture); self.addCleanup(logger.removeHandler, self.capture)
        self._level = logger.level; logger.setLevel(logging.INFO)
        self.addCleanup(logger.setLevel, self._level)

    def test_the_admin_secret_in_a_query_string_is_not_logged(self):
        _access("/api/admin/disk?secret=hunter2-very-secret")
        _access("/api/admin/loss_ratchet?mode=log&secret=hunter2-very-secret")
        text = "\n".join(self.capture.lines)
        self.assertNotIn("hunter2-very-secret", text)
        self.assertIn("/api/admin/loss_ratchet?mode=log&secret=", text)   # the rest of the line stays

    def test_a_candidate_token_is_not_logged(self):
        _access("/api/admin/candidate/model?token=abcDEF123-candidate")
        self.assertNotIn("abcDEF123-candidate", "\n".join(self.capture.lines))

    def test_other_requests_are_logged_unchanged(self):
        _access("/api/leaderboard/daily?days=7&limit=50")
        self.assertIn('"GET /api/leaderboard/daily?days=7&limit=50 HTTP/1.1" 200', self.capture.lines[-1])


if __name__ == "__main__":
    unittest.main()
