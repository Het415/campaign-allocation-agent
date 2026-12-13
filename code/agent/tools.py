"""Tool definitions exposed to the planner and their implementations."""

from __future__ import annotations

import ast
import json
import math
import operator
from datetime import date, timedelta
from typing import Any

from .context import analyze_comparison
from .creative import CreativeInspector
from .data import Dataset
from .evidence import Candidate, build_candidates, visible
from .planner import RANKINGS, allocate

PAIR = {"type": "object", "properties": {"ad_id": {"type": "string"}, "scope_id": {"type": "string"}}, "required": ["ad_id", "scope_id"]}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_creative",
        "description": "Visual and textual facts for one ad: caption, CTA, format, and a description of its image or a timestamped "
                       "timeline of its video (on-screen text, people, products, key message moments). Pass delivery_id to also get "
                       "the playback window that actually played in that delivery. Works for client and peer ads.",
        "input_schema": {"type": "object", "properties": {
            "ad_id": {"type": "string"}, "delivery_id": {"type": "string"}}, "required": ["ad_id"]},
    },
    {
        "name": "check_creative_requirement",
        "description": "Ask the vision model whether an ad exactly as delivered satisfies a slot requirement (e.g. from an ad limit's "
                       "reason). It looks at the actual frames of the footage that played in the given delivery (or the still), plus "
                       "caption and CTA, and returns satisfies true/false/null with per-condition evidence and the deciding reference. "
                       "Required before funding any ad whose active limit carries a creative requirement.",
        "input_schema": {"type": "object", "properties": {
            "ad_id": {"type": "string"},
            "requirement": {"type": "string", "description": "The requirement text, verbatim from the active ad limit or the request."},
            "delivery_id": {"type": "string", "description": "The delivery whose played window applies (from the candidate row)."}},
            "required": ["ad_id", "requirement"]},
    },
    {
        "name": "get_delivery_records",
        "description": "Every raw record for a delivery (client or peer): the delivery row, all outcome and secondary reports with "
                       "visible_at_cutoff flags and measurement definitions, A/B assignments and video segments.",
        "input_schema": {"type": "object", "properties": {"delivery_id": {"type": "string"}}, "required": ["delivery_id"]},
    },
    {
        "name": "analyze_comparison",
        "description": "Per-arm results at the cutoff for a completed A/B comparison id (pooled over each arm's deliveries) and the "
                       "catalog differences between the arms' ads.",
        "input_schema": {"type": "object", "properties": {"comparison_id": {"type": "string"}}, "required": ["comparison_id"]},
    },
    {
        "name": "allocate",
        "description": "Exact greedy allocator. Ranks admissible placements and fills each up to the tightest of: remaining budget, "
                       "scope cap, active ad limit, any shared cap. Placements blocked by default rules (ineligible scope, unconfirmed "
                       "outcome, secondary failing/pending, $0 limit) are skipped. Encode request-specific rules with the parameters; "
                       "call it with no parameters to reproduce the baseline.",
        "input_schema": {"type": "object", "properties": {
            "ranking": {"type": "string", "enum": sorted(RANKINGS), "description": "Default follows the objective."},
            "budget_usd": {"type": "number", "description": "Override the request budget (rarely needed)."},
            "exclude": {"type": "array", "items": PAIR, "description": "Placements you rejected (e.g. failed creative requirement)."},
            "include_only": {"type": "array", "items": PAIR, "description": "Restrict to these placements."},
            "exclude_scopes": {"type": "array", "items": {"type": "string"}},
            "shared_caps": {"type": "array", "items": {"type": "object", "properties": {
                "ad_ids": {"type": "array", "items": {"type": "string"}},
                "scope_ids": {"type": "array", "items": {"type": "string"}},
                "max_usd": {"type": "number"}, "label": {"type": "string"}}, "required": ["max_usd"]},
                "description": "Caps shared by several ads and/or scopes (empty list = all)."},
            "cap_overrides": {"type": "array", "items": {"type": "object", "properties": {
                "scope_id": {"type": "string"}, "ad_id": {"type": "string"}, "max_usd": {"type": "number"}},
                "required": ["scope_id", "max_usd"]}, "description": "Replace a scope cap (no ad_id) or an ad's cap in a scope when the request states a different current figure."},
            "min_outcomes": {"type": "integer", "description": "Minimum confirmed qualifying outcomes required to fund a placement."},
            "one_ad_per_scope": {"type": "boolean"},
            "max_placements": {"type": "integer"},
            "fixed_blocks": {"type": "array", "items": {"type": "object", "properties": {
                "ad_id": {"type": "string"}, "scope_id": {"type": "string"}, "amount_usd": {"type": "number"}},
                "required": ["ad_id", "scope_id", "amount_usd"]}, "description": "All-or-nothing blocks at a signed amount."},
            "value_per_outcome": {"type": "object", "additionalProperties": {"type": "number"},
                                  "description": "Per-ad contribution per qualifying outcome (USD) when the request states it; recomputes net value."},
        }},
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression exactly (+ - * / // % **, round, min, max, floor, ceil, abs, sum). "
                       "Use for every derived number you report (rates, cushions, projections, test costs).",
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
    {
        "name": "schedule_test",
        "description": "Exact timing, inventory and cost for a proposed test slot from a signed test note. The start date is "
                       "day zero; result date = start + full delivery days (ceil(needed_per_arm / per_day_per_arm)) + review days. "
                       "Use it for every result date, fits_deadline, inventory feasibility and test cost you report.",
        "input_schema": {"type": "object", "properties": {
            "start_date": {"type": "string", "description": "YYYY-MM-DD, day zero"},
            "needed_per_arm": {"type": "number"},
            "per_day_per_arm": {"type": "number"},
            "review_days": {"type": "number", "description": "days after delivery before the result settles"},
            "available_per_arm": {"type": "number"},
            "deadline": {"type": "string", "description": "YYYY-MM-DD the result must be ready by (on or before)"},
            "arms": {"type": "integer", "description": "default 2"},
            "cost_per_arm_usd": {"type": "number"},
            "one_time_cost_usd": {"type": "number"},
            "total_cost_usd": {"type": "number", "description": "if the note prices the whole slot"},
            "available_for_test_usd": {"type": "number"},
        }, "required": ["start_date", "needed_per_arm", "per_day_per_arm", "review_days"]},
    },
    {
        "name": "submit_plan",
        "description": "Submit the final plan. It is verified against the records (eligibility, caps, ad limits, budget, secondary "
                       "limit, creative checks, citations). Errors come back for you to fix; on success the case is finished.",
        "input_schema": {"type": "object", "properties": {
            "allocations": {"type": "array", "items": {"type": "object", "properties": {
                "ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"}, "allocation_usd": {"type": "number"}},
                "required": ["ad_variant_id", "scope_id", "allocation_usd"]}},
            "value_per_outcome": {"type": "object", "additionalProperties": {"type": "number"},
                                  "description": "Same per-ad values passed to allocate, if any."},
            "metric_rows": {"type": "array", "items": {"type": "object", "properties": {
                "ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"},
                "extras": {"type": "object", "description": "Request-specific computed figures for this placement."}},
                "required": ["ad_variant_id", "scope_id"]}},
            "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
                "ad_variant_id": {"type": ["string", "null"]}, "element": {"type": "string"},
                "proposed_change": {"type": "string"}, "reference": {"type": "string"},
                "reason": {"type": "string"}, "source_id": {"type": "string"}},
                "required": ["ad_variant_id", "element", "proposed_change"]}},
            "comparisons": {"type": "array", "items": {"type": "object", "properties": {
                "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                "comparison_id": {"type": ["string", "null"]},
                "arms": {"type": "array", "items": {"type": "string"}},
                "varied": {"type": "array", "items": {"type": "string"}},
                "held_fixed": {"type": "array", "items": {"type": "string"}},
                "finding": {"type": "string"}, "decision_rule": {"type": "string"},
                "arm_results": {"type": "array", "items": {"type": "object"}},
                "estimated_cost_usd": {"type": "number"}, "available_for_test_usd": {"type": "number"},
                "fits_budget": {"type": "boolean"}, "fits_deadline": {"type": "boolean"}},
                "required": ["status", "arms", "varied", "held_fixed"]}},
            "evidence_refs": {"type": "array", "items": {"type": "object", "properties": {
                "source_id": {"type": "string"}, "detail": {"type": "string"}}, "required": ["source_id", "detail"]}},
            "rationale": {"type": "string"},
            "rule_overrides": {"type": "array", "items": {"type": "object", "properties": {
                "ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"}, "justification": {"type": "string"}},
                "required": ["ad_variant_id", "scope_id", "justification"]},
                "description": "Only to fund an ad despite a failed automated creative check, with the frame/copy evidence that the check was wrong."},
        }, "required": ["allocations", "metric_rows", "creative_recommendations", "comparisons", "evidence_refs", "rationale"]},
    },
]


# --------------------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "abs": abs, "sum": sum}


def safe_eval(expr: str) -> float:
    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(e) for e in n.elts]
        raise ValueError(f"unsupported expression element: {ast.dump(n)[:60]}")
    return ev(ast.parse(expr, mode="eval"))


# --------------------------------------------------------------------------- dispatcher
class ToolBox:
    def __init__(self, ds: Dataset, case_id: str, inspector: CreativeInspector):
        self.ds, self.case_id, self.inspector = ds, case_id, inspector
        self.req = ds.requests[case_id]
        self.candidates: list[Candidate] = build_candidates(ds, case_id)
        self.creative_checks: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []

    def candidates_with(self, value_per_outcome: dict[str, float] | None) -> list[Candidate]:
        if value_per_outcome:
            return build_candidates(self.ds, self.case_id, value_per_outcome)
        return self.candidates

    def run(self, name: str, args: dict[str, Any]) -> Any:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        return fn(**args)

    def t_inspect_creative(self, ad_id: str, delivery_id: str | None = None) -> Any:
        return self.inspector.ad_view(ad_id, delivery_id, self.case_id)

    def t_check_creative_requirement(self, ad_id: str, requirement: str, delivery_id: str | None = None) -> Any:
        if delivery_id is None:
            dels = [d for c in self.candidates if c.ad_id == ad_id for d in c.delivery_ids]
            delivery_id = dels[0] if len(dels) == 1 else None
        others = list(dict.fromkeys(c.ad_id for c in self.candidates if c.ad_id != ad_id))
        verdict = self.inspector.check_requirement(ad_id, requirement, delivery_id, self.case_id, alternatives=others)
        self.creative_checks[(ad_id, requirement.strip())] = verdict
        # Also register under the exact active-limit reason if the model paraphrased whitespace.
        for c in self.candidates:
            if c.ad_id == ad_id and c.ad_limit and " ".join(c.ad_limit.get("reason", "").split()) == " ".join(requirement.split()):
                self.creative_checks[(ad_id, c.ad_limit["reason"])] = verdict
        return verdict

    def t_get_delivery_records(self, delivery_id: str) -> Any:
        d = self.ds.deliveries.get(delivery_id)
        if not d:
            return {"error": f"unknown delivery {delivery_id}"}
        as_of = self.req["as_of"]
        return {
            "delivery": d,
            "scope": self.ds.scopes.get(d["scope_id"]),
            "ad": self.ds.ads.get(d["ad_id"]),
            "outcome_reports": [dict(o, visible_at_cutoff=visible(o, as_of)) for o in sorted(self.ds.outcomes_by_delivery.get(delivery_id, []), key=lambda o: o["reported_on"])],
            "secondary_reports": [dict(s, visible_at_cutoff=visible(s, as_of)) for s in sorted(self.ds.secondaries_by_delivery.get(delivery_id, []), key=lambda s: s["reported_on"])],
            "ab_assignments": self.ds.ab_by_delivery.get(delivery_id, []),
            "video_segments": sorted(self.ds.segments_by_delivery.get(delivery_id, []), key=lambda s: s["segment_start_ms"]),
        }

    def t_analyze_comparison(self, comparison_id: str) -> Any:
        if comparison_id not in self.ds.ab_by_comparison:
            return {"error": f"unknown comparison {comparison_id}"}
        return analyze_comparison(self.ds, comparison_id, self.req)

    def t_allocate(self, ranking: str | None = None, budget_usd: float | None = None, exclude=None, include_only=None,
                   exclude_scopes=None, shared_caps=None, cap_overrides=None, min_outcomes=None, one_ad_per_scope=False,
                   max_placements=None, fixed_blocks=None, value_per_outcome=None) -> Any:
        cands = self.candidates_with(value_per_outcome)
        return allocate(
            cands, budget_usd if budget_usd is not None else (self.req["budget_usd"] or 0.0), self.req["objective"],
            ranking=ranking, include=include_only, exclude=exclude, exclude_scopes=exclude_scopes,
            shared_caps=shared_caps, cap_overrides=cap_overrides, min_outcomes=min_outcomes,
            one_ad_per_scope=bool(one_ad_per_scope), max_placements=max_placements, fixed_blocks=fixed_blocks,
        )

    def t_calculate(self, expression: str) -> Any:
        try:
            v = safe_eval(expression)
            return {"expression": expression, "value": round(v, 6) if isinstance(v, float) else v}
        except Exception as e:  # report, don't crash the loop
            return {"error": str(e)}


    def t_schedule_test(self, start_date: str, needed_per_arm: float, per_day_per_arm: float, review_days: float,
                        available_per_arm: float | None = None, deadline: str | None = None, arms: int | None = None,
                        cost_per_arm_usd: float | None = None, one_time_cost_usd: float | None = None,
                        total_cost_usd: float | None = None, available_for_test_usd: float | None = None) -> Any:
        return schedule_test(start_date, needed_per_arm, per_day_per_arm, review_days, available_per_arm, deadline,
                             arms, cost_per_arm_usd, one_time_cost_usd, total_cost_usd, available_for_test_usd)


def schedule_test(start_date: str, needed_per_arm: float, per_day_per_arm: float, review_days: float,
                  available_per_arm: float | None = None, deadline: str | None = None, arms: int | None = None,
                  cost_per_arm_usd: float | None = None, one_time_cost_usd: float | None = None,
                  total_cost_usd: float | None = None, available_for_test_usd: float | None = None) -> dict[str, Any]:
    try:
        start = date.fromisoformat(start_date[:10])
        if per_day_per_arm <= 0:
            return {"error": "per_day_per_arm must be positive"}
        delivery_days = math.ceil(needed_per_arm / per_day_per_arm - 1e-9)
        result = start + timedelta(days=delivery_days + int(math.ceil(review_days)))
        out: dict[str, Any] = {"start_date (day 0)": start.isoformat(), "delivery_days": delivery_days,
                               "review_days": review_days, "result_date": result.isoformat()}
        if available_per_arm is not None:
            out["inventory_ok"] = available_per_arm >= needed_per_arm
        if deadline:
            out["deadline"] = deadline[:10]
            out["fits_deadline"] = result <= date.fromisoformat(deadline[:10])
        n = arms or 2
        if total_cost_usd is not None:
            cost = total_cost_usd
        elif cost_per_arm_usd is not None:
            cost = n * cost_per_arm_usd + (one_time_cost_usd or 0)
        else:
            cost = None
        if cost is not None:
            out["estimated_cost_usd"] = round(cost, 2)
            if available_for_test_usd is not None:
                out["available_for_test_usd"] = available_for_test_usd
                out["fits_budget"] = cost <= available_for_test_usd + 1e-9
        return out
    except Exception as e:  # report, don't crash the loop
        return {"error": str(e)}


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)
