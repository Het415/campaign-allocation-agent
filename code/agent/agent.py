"""Per-case agent loop: dossier -> tool use -> verified plan.

The model drives the investigation (which creatives to inspect, which slot
requirements to verify, how to encode request rules in the allocator) and
writes the plan; the validator enforces the hard constraints and sends errors
back until the plan passes. Every turn is written to a trace file.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from typing import Any

from .context import build_dossier, render_dossier
from .creative import CreativeInspector
from .data import Dataset
from .llm import LLMClient, text_of
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS, ToolBox, dumps
from .validate import PlanValidator

MAX_TURNS = 16
MAX_SUBMITS = 4
TOOL_RESULT_CHARS = 14000


PLAN_LIST_FIELDS = ("allocations", "metric_rows", "creative_recommendations", "comparisons", "evidence_refs", "rule_overrides")


def coerce_plan(args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Models occasionally send a nested array as a JSON string; decode those, drop non-object items.
    A string that does not decode cleanly is reported back instead of being silently dropped."""
    out = dict(args)
    problems: list[str] = []
    for k in PLAN_LIST_FIELDS + ("value_per_outcome",):
        v = out.get(k)
        if isinstance(v, str):
            try:
                out[k] = json.loads(v)
            except json.JSONDecodeError as e:
                problems.append(f"'{k}' arrived as a malformed string ({e.msg} at char {e.pos}); resend it as a JSON "
                                f"{'object' if k == 'value_per_outcome' else 'array of objects'}, not a string")
                out[k] = [] if k != "value_per_outcome" else {}
    for k in PLAN_LIST_FIELDS:
        v = out.get(k)
        if v is None:
            out[k] = []
        elif isinstance(v, dict):
            out[k] = [v]
        elif isinstance(v, list):
            out[k] = [x for x in v if isinstance(x, dict)]
    if not isinstance(out.get("value_per_outcome"), dict):
        out["value_per_outcome"] = {}
    return out, problems


def _block_dict(b: Any) -> dict[str, Any]:
    return b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else dict(b)


def _with_cache_breakpoints(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the dossier and the newest message as cache breakpoints (prefix caching across turns)."""
    out = []
    for i, m in enumerate(messages):
        content = m["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        content = [dict(_block_dict(b)) for b in content]
        for b in content:
            b.pop("cache_control", None)
        if (i == 0 or i == len(messages) - 1) and content and content[-1].get("type") in ("text", "tool_result"):
            content[-1]["cache_control"] = {"type": "ephemeral"}
        out.append({"role": m["role"], "content": content})
    return out


class CampaignAgent:
    def __init__(self, ds: Dataset, llm: LLMClient, model: str, inspector: CreativeInspector, traces_dir: str):
        self.ds, self.llm, self.model, self.inspector = ds, llm, model, inspector
        self.traces_dir = traces_dir
        os.makedirs(traces_dir, exist_ok=True)

    def run(self, case_id: str) -> dict[str, Any]:
        started = time.time()
        trace: dict[str, Any] = {"case_id": case_id, "model": self.model, "turns": [], "submissions": []}
        try:
            result = self._run(case_id, trace)
        except Exception as e:  # never lose a case: fall back to the verified baseline
            trace["error"] = f"{type(e).__name__}: {e}"
            trace["traceback"] = traceback.format_exc()[-3000:]
            result = self._fallback(case_id, trace)
        trace["seconds"] = round(time.time() - started, 1)
        trace["final"] = result
        with open(os.path.join(self.traces_dir, f"{case_id}.json"), "w", encoding="utf-8") as fh:
            json.dump(trace, fh, ensure_ascii=False, indent=1, default=str)
        return result

    def _run(self, case_id: str, trace: dict[str, Any]) -> dict[str, Any]:
        dossier = build_dossier(self.ds, case_id)
        box = ToolBox(self.ds, case_id, self.inspector)
        trace["dossier_summary"] = {
            "scopes": [s["scope_id"] for s in dossier["scopes"]],
            "candidates": len(dossier["candidates"]),
            "creative_requirements": dossier["creative_requirements_to_verify"],
            "comparisons": [c["comparison_id"] for c in dossier["comparisons"]],
            "baseline_allocation": dossier["baseline_allocation"]["allocations"],
        }
        messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": (
            render_dossier(dossier)
            + "\n\nPlan this request. Verify any creative requirements on placements you might fund, encode request-specific "
              "rules with allocate, answer every ask in the request, then call submit_plan."
        )}]}]
        system = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
        submits = 0
        nudges = 0
        last_valid: dict[str, Any] | None = None

        for turn in range(MAX_TURNS):
            resp = self.llm.create(
                model=self.model, purpose="planner", case_id=case_id, system=system, tools=TOOLS,
                messages=_with_cache_breakpoints(messages), max_tokens=16000,
            )
            content = [_block_dict(b) for b in resp.content]
            messages.append({"role": "assistant", "content": content})
            tool_uses = [b for b in content if b.get("type") == "tool_use"]
            trace["turns"].append({
                "turn": turn, "stop_reason": resp.stop_reason,
                "text": text_of(resp)[:2000],
                "tool_calls": [{"name": t["name"], "input": t["input"]} for t in tool_uses],
                "usage": {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens,
                          "cache_read": getattr(resp.usage, "cache_read_input_tokens", 0)},
            })
            if not tool_uses:
                nudges += 1
                if nudges > 2:
                    break
                messages.append({"role": "user", "content": [{"type": "text", "text": "Call submit_plan with your final plan now."}]})
                continue

            results = []
            done: dict[str, Any] | None = None
            submitted_this_turn = False
            for tu in tool_uses:
                name, args = tu["name"], tu.get("input") or {}
                if name == "submit_plan" and submitted_this_turn:
                    # Only the first plan in a turn is reviewed; a later one would bypass that review.
                    results.append({"type": "tool_result", "tool_use_id": tu["id"], "is_error": True, "content": dumps(
                        {"status": "ignored", "note": "Only one submit_plan per turn is reviewed; read its result first."})})
                    continue
                if name == "submit_plan":
                    submitted_this_turn = True
                    submits += 1
                    args, problems = coerce_plan(args)
                    cands = box.candidates_with(args.get("value_per_outcome"))
                    validator = PlanValidator(self.ds, case_id, cands, box.creative_checks)
                    errors, warnings = validator.validate(args)
                    errors = problems + errors
                    trace["submissions"].append({"attempt": submits, "errors": errors, "warnings": warnings, "plan": args})
                    if not errors and warnings and not trace.get("warned"):
                        # One chance to address soft issues; an unchanged resubmission is accepted.
                        trace["warned"] = True
                        last_valid = validator.assemble(args)
                        payload = {"status": "needs_review", "warnings": warnings,
                                   "note": "Fix these if they apply and call submit_plan again; resubmit unchanged if they do not."}
                        results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": dumps(payload)})
                        continue
                    if not errors:
                        last_valid = validator.assemble(args)
                        done = last_valid
                        payload = {"status": "accepted", "warnings": warnings}
                    else:
                        payload = {"status": "rejected", "errors": errors, "warnings": warnings,
                                   "attempts_left": max(0, MAX_SUBMITS - submits)}
                    results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": dumps(payload), "is_error": bool(errors)})
                else:
                    try:
                        out = box.run(name, args)
                        s = dumps(out)
                        if len(s) > TOOL_RESULT_CHARS:
                            s = s[:TOOL_RESULT_CHARS] + '..."(truncated)"'
                        results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": s})
                    except Exception as e:
                        results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": f"error: {type(e).__name__}: {e}", "is_error": True})
                    trace["turns"][-1].setdefault("tool_results", []).append({"name": name, "result": results[-1]["content"][:3000]})
            messages.append({"role": "user", "content": results})
            if done is not None:
                trace["status"] = "accepted"
                trace["creative_checks"] = [dict(v, key_ad=k[0]) for k, v in box.creative_checks.items()]
                return done
            if submits >= MAX_SUBMITS:
                break

        trace["status"] = "no_valid_plan"
        trace["creative_checks"] = [dict(v, key_ad=k[0]) for k, v in box.creative_checks.items()]
        return last_valid or self._fallback(case_id, trace)

    def _fallback(self, case_id: str, trace: dict[str, Any]) -> dict[str, Any]:
        """Baseline allocation restricted to placements without unverified creative requirements."""
        from .context import baseline_plan, has_creative_requirement
        from .evidence import build_candidates
        cands = build_candidates(self.ds, case_id)
        safe = [c for c in cands if not (c.ad_limit and has_creative_requirement(c.ad_limit.get("reason")))]
        base = baseline_plan(self.ds, case_id, safe)
        req = self.ds.requests[case_id]
        plan = {
            "allocations": [{"ad_variant_id": a["ad_variant_id"], "scope_id": a["scope"]["scope_id"], "allocation_usd": a["allocation_usd"]} for a in base["allocations"]],
            "metric_rows": [{"ad_variant_id": c.ad_id, "scope_id": c.scope_id} for c in cands if c.scope_eligible],
            "creative_recommendations": [], "comparisons": [], "evidence_refs": [],
            "rationale": (f"Fallback plan: funded placements have confirmed {req['success_event']} results and pass the "
                          f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']:g}% limit, ranked by "
                          f"{req['objective']} within scope caps and ad limits. Placements with unverified creative requirements are held."),
        }
        trace["fallback"] = True
        return PlanValidator(self.ds, case_id, cands, {}).assemble(plan)
