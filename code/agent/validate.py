"""Deterministic plan verification and output assembly.

The planner submits allocations, metric rows to report, creative ideas,
comparisons, citations and a rationale. This module:
  * rejects plans that break hard rules (eligibility, caps, ad limits, budget,
    unsettled or failing secondary metric, unverified creative requirement,
    unknown records), returning precise errors for the model to fix;
  * builds the exact output columns, recomputing every metric from the records
    so the numbers in decision_metrics_json never depend on model arithmetic.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .context import has_creative_requirement
from .data import Dataset
from .evidence import Candidate, r2

# Soft nudges from the request wording (the planner decides; these only ask it to look again)
ASKS_FOR_TEST = re.compile(r"\bpropose\b|follow-up (a/b )?test|recommend (a|one) .*test|draft a .*test|sketch|design (a|an|one) .*test"
                           r"|a/b design|what (should|would|to) (we |you )?test|how would you test", re.I)
ASKS_ABOUT_COMPLETED = re.compile(r"completed (comparison|test|trial|a/b)|finished (test|a/b)|a/b report|both completed arms"
                                  r"|existing experiment|past readout|readout", re.I)

# "$15 stays unallocated", "leaving $25 unallocated", "unallocated: $30" (a consistency check on the LLM's prose)
UNALLOCATED_PHRASE = re.compile(
    r"\$([\d,]+(?:\.\d+)?)(?:\s+of\s+(?:the\s+|its\s+|our\s+)?\$[\d,]+(?:\.\d+)?(?:\s+(?:budget|total|balance))?)?"
    r"\s+(?:(?:stays?|remains?|is|are|will|be|left|kept|held|goes|go|still)\s+){0,3}unallocated"
    r"|unallocated(?:\s+(?:budget|amount|is|of|at|stays|remains))*[\s:=]+\$([\d,]+(?:\.\d+)?)", re.I)
PLACEHOLDER = re.compile(r"\bplaceholder\b|\bTBD\b|\blorem ipsum\b|\bto be (?:written|filled)\b", re.I)

OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]


def _num(x: Any) -> Any:
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def metric_row(c: Candidate, req: dict[str, Any], extras: dict[str, Any] | None = None) -> dict[str, Any]:
    obj = req["objective"]
    if obj == "net_value":
        value, unit = c.net_value, "USD"
    elif obj == "max_confirmed_outcomes":
        value, unit = c.outcomes, "count"
    else:
        value, unit = c.cpo, "USD"
    pstatus = c.outcome_status
    if pstatus == "confirmed" and value is None:
        pstatus = "unavailable"  # e.g. zero outcomes -> no cost per outcome
    sec = c.secondary
    row: dict[str, Any] = {
        "ad_variant_id": c.ad_id,
        "scope": {"scope_id": c.scope_id},
        "spend_usd": _num(c.spend_usd),
        "qualifying_outcomes": c.outcomes if c.outcome_status == "confirmed" else None,
        "primary": {"name": obj, "value": _num(value) if pstatus == "confirmed" else None, "unit": unit, "status": pstatus},
        "secondary": {
            "name": req["secondary_metric"],
            "value": _num(sec.get("rate_pct")) if sec.get("status") == "confirmed" else None,
            "unit": "percent",
            "numerator": sec.get("numerator"),
            "denominator": sec.get("denominator"),
            "status": sec.get("status"),
            "operator": req["secondary_operator"],
            "limit": _num(req["secondary_limit_pct"]),
            "meets_limit": sec.get("meets_limit"),
        },
    }
    if obj == "net_value" and c.value_per_outcome is not None:
        row["value_per_outcome_usd"] = _num(c.value_per_outcome)
        row["net_value_per_usd"] = c.net_value_per_usd
    if sec.get("settles_on"):
        row["secondary"]["settles_on"] = sec["settles_on"]
    if c.outcome_status == "pending" and c.outcome_settles_on:
        row["primary"]["settles_on"] = c.outcome_settles_on
    for k, v in (extras or {}).items():
        if k not in row and v is not None:
            row[k] = v
    return row


class PlanValidator:
    def __init__(self, ds: Dataset, case_id: str, candidates: list[Candidate], creative_checks: dict[tuple[str, str], dict]):
        self.ds = ds
        self.case_id = case_id
        self.req = ds.requests[case_id]
        self.cands = {(c.ad_id, c.scope_id): c for c in candidates}
        self.creative_checks = creative_checks  # (ad_id, requirement) -> verdict

    def validate(self, plan: dict[str, Any]) -> tuple[list[str], list[str]]:
        errors: list[str] = []
        warnings: list[str] = []
        req = self.req
        budget = req["budget_usd"] or 0.0
        allocs = plan.get("allocations") or []
        total = 0.0
        per_scope: dict[str, float] = {}
        per_ad_scope: dict[tuple[str, str], float] = {}
        overrides = {(o.get("ad_variant_id"), o.get("scope_id")) for o in plan.get("rule_overrides") or []}
        for a in allocs:
            ad, sc, amt = a.get("ad_variant_id"), a.get("scope_id"), a.get("allocation_usd")
            if not isinstance(amt, (int, float)) or amt <= 0:
                errors.append(f"allocation {ad}@{sc}: amount must be a positive number")
                continue
            c = self.cands.get((ad, sc))
            if c is None:
                errors.append(f"allocation {ad}@{sc}: no delivery evidence for this ad in this case scope")
                continue
            total += amt
            per_scope[sc] = per_scope.get(sc, 0.0) + amt
            per_ad_scope[(ad, sc)] = per_ad_scope.get((ad, sc), 0.0) + amt
            if not c.scope_eligible:
                errors.append(f"allocation {ad}@{sc}: scope is not eligible")
            if c.outcome_status != "confirmed" or not c.outcomes:
                errors.append(f"allocation {ad}@{sc}: primary outcome is {c.outcome_status} at the cutoff")
            sec = c.secondary
            if sec.get("status") != "confirmed":
                errors.append(f"allocation {ad}@{sc}: secondary metric is {sec.get('status')} at the cutoff, so the limit cannot be shown to pass")
            elif c.meets_limit is False:
                errors.append(f"allocation {ad}@{sc}: secondary {sec.get('rate_pct')}% fails {req['secondary_operator']} {req['secondary_limit_pct']}%")
            if c.ad_limit:
                reason = c.ad_limit.get("reason", "")
                if has_creative_requirement(reason):
                    verdict = self.creative_checks.get((ad, reason))
                    if verdict is None:
                        errors.append(f"allocation {ad}@{sc}: active limit {c.ad_limit['limit_id']} has a creative requirement; call check_creative_requirement for {ad} first")
                    elif verdict.get("satisfies") is False and (ad, sc) not in overrides:
                        errors.append(f"allocation {ad}@{sc}: creative check says the delivered ad does not satisfy {c.ad_limit['limit_id']}")
        for sc, used in per_scope.items():
            c = next(c for (a, s), c in self.cands.items() if s == sc)
            if c.scope_cap is not None and used > c.scope_cap + 1e-6:
                errors.append(f"scope {sc}: allocations ${used:g} exceed the scope cap ${c.scope_cap:g}")
        for (ad, sc), used in per_ad_scope.items():
            c = self.cands[(ad, sc)]
            if c.ad_limit and c.ad_limit.get("max_spend_usd") is not None and used > c.ad_limit["max_spend_usd"] + 1e-6:
                errors.append(f"allocation {ad}@{sc}: ${used:g} exceeds active ad limit ${c.ad_limit['max_spend_usd']:g} ({c.ad_limit['limit_id']})")
        if total > budget + 1e-6:
            errors.append(f"allocations total ${total:g} exceed the ${budget:g} budget")

        for row in plan.get("metric_rows") or []:
            if (row.get("ad_variant_id"), row.get("scope_id")) not in self.cands:
                errors.append(f"metric_rows: {row.get('ad_variant_id')}@{row.get('scope_id')} is not a candidate in this case")

        for ref in plan.get("evidence_refs") or []:
            sid = str(ref.get("source_id", ""))
            if not self.ds.source_exists(sid):
                errors.append(f"evidence_refs: unknown source_id {sid}")
                continue
            kind, row = self.ds.record_index.get(sid, (None, None))
            if kind in ("outcome_report", "secondary_report", "video_segment") and row.get("delivery_id") in self.ds.deliveries:
                d = self.ds.deliveries[row["delivery_id"]]
                detail = str(ref.get("detail") or "")
                wrong = [x for x in re.findall(r"\b(?:ad|scope)_\d+\b", detail) if x not in (d["ad_id"], d["scope_id"])]
                if wrong:
                    warnings.append(f"evidence_refs: {sid} belongs to {d['ad_id']} in {d['scope_id']} (via {d['delivery_id']}), but its note mentions {', '.join(sorted(set(wrong)))}")
            if row and isinstance(row, dict) and row.get("reported_on") and row["reported_on"] > req["as_of"]:
                warnings.append(f"evidence_refs: {sid} was reported on {row['reported_on']}, after the {req['as_of']} cutoff; only cite it to explain why it cannot be used")

        for cmp_ in plan.get("comparisons") or []:
            st = cmp_.get("status")
            if st == "analyzed":
                cid = cmp_.get("comparison_id")
                if cid not in self.ds.ab_by_comparison:
                    errors.append(f"comparisons: analyzed comparison_id {cid} does not exist")
                else:
                    arms = {r["arm_id"] for r in self.ds.ab_by_comparison[cid]}
                    bad = [a for a in cmp_.get("arms") or [] if a not in arms]
                    if bad:
                        errors.append(f"comparisons: {cid} has no arms {bad} (valid: {sorted(arms)})")
                if not cmp_.get("finding"):
                    errors.append(f"comparisons: analyzed {cid} needs a finding")
            elif st == "proposed":
                if cmp_.get("comparison_id") not in (None, "", "null"):
                    errors.append("comparisons: a proposed test must use comparison_id null")
                if not cmp_.get("decision_rule"):
                    errors.append("comparisons: a proposed test needs a decision_rule")
                q = req["question"].lower()
                if re.search(r"per arm|per-arm|each arm|\$\d+[^.]*\bfee\b|test (price|cost)", q) and \
                        any(cmp_.get(k) is None for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget")):
                    warnings.append("comparisons: the request gives test prices; give numeric estimated_cost_usd (all arms at the "
                                    "stated price or minimum, plus one-time fees), available_for_test_usd and fits_budget")
            else:
                errors.append(f"comparisons: status must be 'analyzed' or 'proposed', got {st!r}")
            for f in ("arms", "varied", "held_fixed"):
                if not isinstance(cmp_.get(f), list) or not all(isinstance(x, str) for x in cmp_.get(f)):
                    errors.append(f"comparisons: '{f}' must be a list of strings")
                elif st in ("analyzed", "proposed") and not (st == "analyzed" and f == "held_fixed") \
                        and len([x for x in cmp_[f] if x.strip()]) < (2 if f == "arms" else 1):
                    errors.append(f"comparisons: '{f}' is empty; {'an' if st == 'analyzed' else 'a'} {st} comparison needs "
                                  + ("at least two arms" if f == "arms" else f"at least one '{f}' item")
                                  + ". If you are not proposing a test, leave it out of comparisons and say why in the rationale")
        q = req["question"].lower()
        comps = [c for c in plan.get("comparisons") or [] if isinstance(c, dict)]
        statuses = {c.get("status") for c in comps}
        ab_tests_available = any(
            self.ds.ab_by_delivery.get(d["delivery_id"])
            for sc in self.ds.scopes_by_case.get(self.case_id, []) for d in self.ds.deliveries_by_scope.get(sc["scope_id"], []))
        if ASKS_FOR_TEST.search(q) and "proposed" not in statuses:
            warnings.append("comparisons: the request asks you to propose/sketch a test; add one proposed comparison")
        if ASKS_ABOUT_COMPLETED.search(q) and "analyzed" not in statuses and ab_tests_available:
            warnings.append("comparisons: the request refers to a completed comparison; analyze it (analyze_comparison) and report it")

        for cr in plan.get("creative_recommendations") or []:
            ad = cr.get("ad_variant_id")
            if ad is not None and ad not in self.ds.ads:
                errors.append(f"creative_recommendations: unknown ad {ad}")
            if not cr.get("element") or not cr.get("proposed_change"):
                errors.append("creative_recommendations: each entry needs element and proposed_change")

        if not (plan.get("rationale") or "").strip():
            errors.append("rationale is required")
        elif len(str(plan["rationale"]).split()) < 12 or PLACEHOLDER.search(str(plan["rationale"])):
            errors.append("rationale must be 2-3 real sentences explaining the decision (no placeholder text)")
        elif len(str(plan.get("rationale")).split()) > 70:
            warnings.append(f"rationale is {len(str(plan.get('rationale')).split())} words; keep it to at most 50 words (2-3 short sentences)")
        if (plan.get("rationale") or "").strip() and total <= budget + 1e-6:
            left = round(budget - total, 2)
            for m in UNALLOCATED_PHRASE.finditer(str(plan["rationale"])):
                said = float((m.group(1) or m.group(2)).replace(",", ""))
                if abs(said - left) > 0.5:
                    warnings.append(f"rationale says ${said:g} is unallocated, but these allocations leave ${left:g} "
                                    "unallocated (test spend does not reduce unallocated_budget_usd); fix the rationale")
                    break
        return errors, warnings

    # ------------------------------------------------------------------ assembly
    def assemble(self, plan: dict[str, Any]) -> dict[str, Any]:
        req = self.req
        budget = req["budget_usd"] or 0.0
        allocations = []
        for a in plan.get("allocations") or []:
            allocations.append({"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope_id"]},
                                "allocation_usd": _num(r2(float(a["allocation_usd"])))})
        total = sum(a["allocation_usd"] for a in allocations)
        unallocated = _num(r2(budget - total))

        rows, seen = [], set()
        extras = {(m.get("ad_variant_id"), m.get("scope_id")): m.get("extras") or {} for m in plan.get("metric_rows") or []}
        order = [(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations] + list(extras.keys())
        for key in order:
            if key in seen or key not in self.cands:
                continue
            seen.add(key)
            rows.append(metric_row(self.cands[key], req, extras.get(key)))

        refs, seen_refs = [], set()

        def add_ref(sid: str, detail: str) -> None:
            if sid and sid not in seen_refs:
                seen_refs.add(sid)
                refs.append({"source_id": sid, "detail": detail})

        add_ref(self.case_id, f"Request: ${budget:g} budget, {req['objective']} on {req['success_event']}, "
                              f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']:g}%, cutoff {req['as_of']}.")
        for r in plan.get("evidence_refs") or []:
            add_ref(str(r.get("source_id")), str(r.get("detail") or ""))
        for a in allocations:
            c = self.cands[(a["ad_variant_id"], a["scope"]["scope_id"])]
            add_ref(c.scope_id, f"Eligible placement with a ${c.scope_cap:g} scope cap." if c.scope_cap is not None
                    else "Eligible placement with no scope-level cap; ad limits and budget bind.")
            for d in c.delivery_ids:
                add_ref(d, f"{c.ad_id} delivery in {c.scope_id}: ${c.spend_usd:g} spend, {c.impressions:,} impressions, {c.clicks:,} clicks.")
            for rid in c.outcome_report_ids:
                add_ref(rid, f"{c.outcomes} qualifying {req['success_event']} outcomes for {c.ad_id} in {c.scope_id}.")
            sec = c.secondary
            for rid in [sec.get("report_id")] + list(sec.get("report_ids") or []):
                if rid:
                    add_ref(rid, f"{req['secondary_metric']}: {sec.get('numerator')} of {sec.get('denominator')} ({sec.get('rate_pct')}%).")
            if c.ad_limit:
                cap = c.ad_limit.get("max_spend_usd")
                add_ref(c.ad_limit["limit_id"], f"Active ad limit {'$' + format(cap, 'g') if cap is not None else '(capacity only)'} for {c.ad_id} in {c.scope_id}.")

        comparisons = []
        for cmp_ in plan.get("comparisons") or []:
            c2 = {k: v for k, v in cmp_.items() if v is not None or k == "comparison_id"}
            if c2.get("status") == "proposed":
                c2["comparison_id"] = None
            comparisons.append(c2)

        creative = [{k: v for k, v in cr.items() if v is not None or k == "ad_variant_id"} for cr in plan.get("creative_recommendations") or []]
        return {
            "case_id": self.case_id,
            "allocations_json": allocations,
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": rows,
            "creative_recommendations_json": creative,
            "comparisons_json": comparisons,
            "evidence_refs_json": refs,
            "rationale": " ".join(str(plan.get("rationale") or "").split()),
        }


def to_csv_row(assembled: dict[str, Any]) -> dict[str, str]:
    def j(x: Any) -> str:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    return {
        "case_id": assembled["case_id"],
        "allocations_json": j(assembled["allocations_json"]),
        "unallocated_budget_usd": j(assembled["unallocated_budget_usd"]),
        "decision_metrics_json": j(assembled["decision_metrics_json"]),
        "creative_recommendations_json": j(assembled["creative_recommendations_json"]),
        "comparisons_json": j(assembled["comparisons_json"]),
        "evidence_refs_json": j(assembled["evidence_refs_json"]),
        "rationale": assembled["rationale"],
    }
