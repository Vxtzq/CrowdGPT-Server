"""Server-side LLM coordinator for crowd research.

Claude reads a numbers-only view of past experiments (validated arm configs
and per-rung loss deltas, never client- or admin-written text) and proposes
new paired experiments through one strictly typed tool. Each proposal goes
through the same allowlist validator as everything else and lands as
``proposed``: an admin must approve it before any unit is signed. The model
never sees the signing key and cannot express code, paths or URLs.

The Anthropic client is injected so tests run without network access; in
production pass ``anthropic.Anthropic()``.
"""
from __future__ import annotations

import json
from typing import Any

from .research import ARCHES, OPTIMIZERS, RUNGS, SCHEDULES, ResearchService, SpecError

MODEL = "claude-opus-5-5"

_ARM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["arch", "d_model", "n_layers", "n_heads", "attn_layers", "seq_len", "batch",
                 "lr", "optimizer", "schedule", "warmup_frac"],
    "properties": {
        "arch": {"type": "string", "enum": list(ARCHES),
                 "description": "rope_attn: attention in every layer. hybrid_mingru: minGRU blocks with "
                                "attention only at attn_layers."},
        "d_model": {"type": "integer", "description": "64..1024, multiple of 32"},
        "n_layers": {"type": "integer", "description": "1..24"},
        "n_heads": {"type": "integer", "description": "1..16, divides d_model, head size >= 16"},
        "attn_layers": {"type": "array", "items": {"type": "integer"},
                        "description": "unique layer indices < n_layers; must be [] for rope_attn"},
        "seq_len": {"type": "integer", "description": "64..2048, multiple of 32"},
        "batch": {"type": "integer", "description": "1..128"},
        "lr": {"type": "number", "description": "1e-5..5e-2"},
        "optimizer": {"type": "string", "enum": list(OPTIMIZERS)},
        "schedule": {"type": "string", "enum": list(SCHEDULES)},
        "warmup_frac": {"type": "number", "description": "0..0.5"},
    },
}

PROPOSE_TOOL = {
    "name": "propose_experiment",
    "description": (
        "Queue one paired experiment for admin review. Both arms run back to back on the same "
        "volunteer machine for the same wall-clock budget; the score is baseline final loss minus "
        "candidate final loss at equal training time. Arms must fit a 4 GB GPU."),
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["baseline", "candidate", "rationale"],
        "properties": {
            "baseline": _ARM_SCHEMA,
            "candidate": _ARM_SCHEMA,
            "rationale": {"type": "string", "description": "One or two sentences for the reviewing admin."},
        },
    },
}

SYSTEM = (
    "You direct a small research budget on a volunteer compute pool that trains language models. "
    "Your goal is to find changes that reach lower loss in the same wall-clock time. "
    f"Experiments run in rungs of {list(RUNGS)} seconds per arm; winners are promoted by successive "
    "halving, so cheap screening at the first rung is the norm. Each experiment should change one "
    "thing relative to its baseline, usually the current best configuration, so results are "
    "attributable. Avoid repeating configurations already tried. Propose experiments only by calling "
    "propose_experiment; an admin reviews every proposal before it runs."
)


class ResearchCoordinator:
    def __init__(self, service: ResearchService, client: Any, *, model: str = MODEL,
                 max_proposals: int = 4, effort: str = "high"):
        self.service, self.client, self.model = service, client, model
        self.max_proposals, self.effort = int(max_proposals), effort

    def _request(self) -> dict:
        view = self.service.coordinator_view()
        prompt = (
            "Experiment history (JSON; meanLossDelta > 0 means the candidate beat its baseline):\n"
            + json.dumps(view, sort_keys=True)
            + f"\n\nPropose up to {self.max_proposals} new experiments."
        )
        return {
            "model": self.model,
            "max_tokens": 16000,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
            "system": SYSTEM,
            "tools": [PROPOSE_TOOL],
            "tool_choice": {"type": "auto"},
            "messages": [{"role": "user", "content": prompt}],
        }

    def run(self) -> dict:
        resp = self.client.beta.messages.create(**self._request())
        accepted, rejected, ids = 0, 0, []
        if resp.stop_reason == "refusal":
            return {"accepted": 0, "rejected": 0, "experimentIds": [], "stopReason": "refusal"}
        for block in resp.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            inp = getattr(block, "input", None)
            if (block.name != PROPOSE_TOOL["name"] or accepted >= self.max_proposals
                    or not isinstance(inp, dict) or set(inp) != {"baseline", "candidate", "rationale"}):
                rejected += 1
                continue
            try:
                e = self.service.propose(inp["baseline"], inp["candidate"], source="llm",
                                         rationale=str(inp["rationale"]))
            except SpecError:
                rejected += 1
                continue
            accepted += 1
            ids.append(e["experimentId"])
        return {"accepted": accepted, "rejected": rejected, "experimentIds": ids,
                "stopReason": resp.stop_reason}


__all__ = ["MODEL", "PROPOSE_TOOL", "SYSTEM", "ResearchCoordinator"]
