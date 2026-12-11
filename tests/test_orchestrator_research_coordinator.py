"""The LLM coordinator proposes experiments; it never approves, signs or runs them."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.identity import NodeIdentity
from orchestrator.research import ResearchService
from orchestrator.research_coordinator import MODEL, PROPOSE_TOOL, ResearchCoordinator
from orchestrator.state import StateStore


def arm(**over):
    a = {"arch": "hybrid_mingru", "d_model": 256, "n_layers": 8, "n_heads": 4,
         "attn_layers": [3, 7], "seq_len": 256, "batch": 16, "lr": 2.4e-3,
         "optimizer": "muon", "schedule": "wsd", "warmup_frac": 0.05}
    a.update(over)
    return a


class FakeMessages:
    def __init__(self, blocks, stop_reason="end_turn"):
        self.blocks, self.stop_reason, self.calls = blocks, stop_reason, []

    def create(self, **kw):
        self.calls.append(kw)
        return NS(content=self.blocks, stop_reason=self.stop_reason)


def fake_client(blocks, stop_reason="end_turn"):
    m = FakeMessages(blocks, stop_reason)
    return NS(beta=NS(messages=m)), m


def tool(inp, name="propose_experiment"):
    return NS(type="tool_use", name=name, input=inp, id="t")


@pytest.fixture
def svc(tmp_path):
    store = StateStore(tmp_path / "s.sqlite3")
    yield ResearchService(store, NodeIdentity.generate(), data_sha256="a" * 64)
    store.close()


def test_valid_proposals_land_as_proposed_only(svc):
    client, m = fake_client([
        NS(type="text", text="thinking aloud"),
        tool({"baseline": arm(), "candidate": arm(lr=3e-3), "rationale": "lr"}),
    ])
    out = ResearchCoordinator(svc, client).run()
    assert out["accepted"] == 1 and out["rejected"] == 0
    [e] = svc.list()
    assert e["status"] == "proposed" and e["source"] == "llm"


def test_invalid_and_foreign_tool_calls_are_dropped(svc):
    client, _ = fake_client([
        tool({"baseline": arm(), "candidate": arm(arch="os.system"), "rationale": ""}),
        tool({"baseline": arm(), "candidate": arm(lr=3e-3), "rationale": "", "code": "x"}),
        tool({"cmd": "rm -rf /"}, name="bash"),
    ])
    out = ResearchCoordinator(svc, client).run()
    assert out == {"accepted": 0, "rejected": 3, "experimentIds": [], "stopReason": "end_turn"}
    assert svc.list() == []


def test_proposal_cap(svc):
    blocks = [tool({"baseline": arm(), "candidate": arm(lr=1e-3 * (i + 1)), "rationale": ""}) for i in range(6)]
    client, _ = fake_client(blocks)
    out = ResearchCoordinator(svc, client, max_proposals=2).run()
    assert out["accepted"] == 2 and out["rejected"] == 4


def test_refusal_proposes_nothing(svc):
    client, _ = fake_client([tool({"baseline": arm(), "candidate": arm(lr=3e-3), "rationale": ""})],
                            stop_reason="refusal")
    assert ResearchCoordinator(svc, client).run()["accepted"] == 0


def test_request_shape_numbers_only_and_one_tool(svc):
    e = svc.propose(arm(), arm(lr=3e-3), source="admin", rationale="SECRET free text")
    client, m = fake_client([])
    ResearchCoordinator(svc, client).run()
    kw = m.calls[0]
    assert kw["model"] == MODEL == "claude-opus-5-5"
    assert kw["tools"] == [PROPOSE_TOOL] and PROPOSE_TOOL["strict"] is True
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["thinking"] == {"type": "adaptive"}
    assert "SECRET" not in json.dumps(kw["messages"])
    assert e["experimentId"] in json.dumps(kw["messages"])


def test_tool_schema_enums_match_validator():
    from orchestrator.research import ARCHES, OPTIMIZERS, SCHEDULES
    props = PROPOSE_TOOL["input_schema"]["properties"]["candidate"]["properties"]
    assert props["arch"]["enum"] == list(ARCHES)
    assert props["optimizer"]["enum"] == list(OPTIMIZERS)
    assert props["schedule"]["enum"] == list(SCHEDULES)
