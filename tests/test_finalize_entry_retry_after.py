"""A stored async-finalize error tells the client how long to wait when it is retryable."""
import json

from crowdgpt_server import server


def _entry(status, retry_after=None):
    return {"done": False, "result": None, "error_status": status,
            "error_detail": "Server busy", "retry_after": retry_after}


def test_stored_busy_keeps_the_retry_after_it_was_raised_with():
    response = server._finalize_entry_response(_entry(503, "120"))
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "120"
    assert json.loads(response.body) == {"detail": "Server busy"}


def test_stored_429_without_a_header_gets_a_default():
    response = server._finalize_entry_response(_entry(429))
    assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0


def test_final_refusals_get_no_retry_after():
    for status in (400, 403, 500):
        assert "retry-after" not in server._finalize_entry_response(_entry(status)).headers


def test_success_replay_is_unchanged():
    response = server._finalize_entry_response({"done": True, "result": {"status": "success"}})
    assert response.status_code == 200 and "retry-after" not in response.headers
