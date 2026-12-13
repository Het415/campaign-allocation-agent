"""Evaluator for the campaign-planning agent.

Reviews every case from evidence retrieval to the final decision:

  Evidence  - citations exist and respect the cutoff; the brief/request, funded
              placements' outcome and secondary reports are cited; creative
              requirements and comparisons were actually retrieved (from traces).
  Reasoning - decision metrics are recomputed independently from the raw SQLite
              records (not via the agent's own evidence module); analyzed
              comparisons use real arms; proposed tests carry the cost/timing
              fields and their arithmetic is consistent.
  Decision  - budget reconciles; funded scopes are eligible and within caps and
              ad limits; every funded placement has a confirmed outcome and a
              confirmed secondary rate that meets the limit; no better eligible
              placement was left unfunded while budget and room remained.
  Judge     - an LLM judge (Claude Haiku 5.5) reads the request, a compact
              evidence digest and the plan, and scores evidence/reasoning/decision.
  Reference - for sample requests, the plan is compared with the worked plan.

Writes evaluation/evaluation.md (one verdict per case) and
evaluation/eval_results.json. Usage of the judge is logged separately.

  python3 code/evaluation/main.py --split scored --output output.csv
  python3 code/evaluation/main.py --split sample --output code/runs/sample/output.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
REPO = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from agent.config import load_settings  # noqa: E402

SPLITS = {"scored": "marketing_requests.csv", "sample": "sample_marketing_requests.csv"}
NON_QUALIFYING = ("dashboard", "operational", "placeholder")


# --------------------------------------------------------------------------- independent recomputation
class Records:
    """Minimal, independent reader of the raw tables used to re-derive metrics."""

    def __init__(self, root: str):
        self.root = root

        def q(db: str, sql: str) -> list[dict[str, Any]]:
            con = sqlite3.connect(os.path.join(root, db))
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute(sql)]
            con.close()
            return rows

        self.scopes = {r["scope_id"]: r for r in q("case_scopes.sqlite", "select * from case_scopes")}
        self.deliveries = q("delivery_report.sqlite", "select * from delivery_report")
        self.outcomes = defaultdict(list)
        for r in q("outcome_reports.sqlite", "select * from outcome_reports"):
            self.outcomes[r["delivery_id"]].append(r)
        self.secondary = defaultdict(list)
        for r in q("secondary_reports.sqlite", "select * from secondary_reports"):
            self.secondary[r["delivery_id"]].append(r)
        self.limits = defaultdict(list)
        for r in q("ad_limits.sqlite", "select * from ad_limits"):
            self.limits[(r["scope_id"], r["ad_id"])].append(r)
        self.ab = defaultdict(set)
        for r in q("ab_tests.sqlite", "select comparison_id, arm_id from ab_tests"):
            self.ab[r["comparison_id"]].add(r["arm_id"])
        self.ids = set(self.scopes) | {d["delivery_id"] for d in self.deliveries} | set(self.ab)
        self.reported_on: dict[str, str] = {}
        for db, table, key in (("outcome_reports.sqlite", "outcome_reports", "report_id"),
                               ("secondary_reports.sqlite", "secondary_reports", "report_id"),
                               ("ad_limits.sqlite", "ad_limits", "limit_id"),
                               ("video_segment_metrics.sqlite", "video_segment_metrics", "segment_report_id")):
            for r in q(db, f"select {key} as k, reported_on from {table}"):
                self.ids.add(r["k"])
                self.reported_on[r["k"]] = r["reported_on"]
        for r in q("ads.sqlite", "select ad_id from ads"):
            self.ids.add(r["ad_id"])
        self.by_scope_ad = defaultdict(list)
        for d in self.deliveries:
            self.by_scope_ad[(d["scope_id"], d["ad_id"])].append(d)

    def placement(self, req: dict[str, Any], scope_id: str, ad_id: str) -> dict[str, Any]:
        as_of = req["as_of"]
        dels = self.by_scope_ad.get((scope_id, ad_id), [])
        spend, outcomes, num, den = 0.0, 0, 0, 0
        o_ok = s_ok = bool(dels)
        for d in dels:
            spend += d["spend_usd"]
            outs = sorted([o for o in self.outcomes[d["delivery_id"]] if o["event"] == req["success_event"] and o["reported_on"] <= as_of
                           and not any(m in (o["measurement_definition"] or "").lower() for m in NON_QUALIFYING)],
                          key=lambda o: (o["reported_on"], o["report_id"]))
            if not outs or outs[-1]["count"] is None:
                o_ok = False
            else:
                outcomes += outs[-1]["count"]
            secs = sorted([s for s in self.secondary[d["delivery_id"]] if s["metric"] == req["secondary_metric"] and s["reported_on"] <= as_of],
                          key=lambda s: (s["reported_on"], s["report_id"]))
            if not secs or secs[-1]["numerator"] is None or not secs[-1]["denominator"]:
                s_ok = False
            else:
                num += secs[-1]["numerator"]
                den += secs[-1]["denominator"]
        rate = 100.0 * num / den if s_ok and den else None
        lim, op = req["secondary_limit_pct"], req["secondary_operator"]
        meets = None if rate is None else (rate <= lim + 1e-9 if op == "<=" else rate >= lim - 1e-9)
        active = sorted([l for l in self.limits.get((scope_id, ad_id), []) if l["effective_on"] <= as_of and l["reported_on"] <= as_of],
                        key=lambda l: (l["effective_on"], l["reported_on"], l["limit_id"]))
        return {
            "exists": bool(dels), "spend": spend, "outcomes": outcomes if o_ok else None,
            "cpo": round(spend / outcomes, 2) if o_ok and outcomes else None,
            "rate": round(rate, 2) if rate is not None else None, "meets": meets,
            "ad_limit": active[-1]["max_spend_usd"] if active else None,
            "ad_limit_reason": active[-1]["reason"] if active else None,
        }


def load_requests(root: str, split: str) -> dict[str, dict[str, Any]]:
    out = {}
    with open(os.path.join(root, SPLITS[split]), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for k in ("budget_usd", "secondary_limit_pct", "outcome_value_usd", "incentive_cost_usd"):
                r[k] = float(r[k]) if r[k] not in ("", None) else None
            out[r["case_id"]] = r
    return out


# --------------------------------------------------------------------------- deterministic checks
def check_case(req: dict[str, Any], row: dict[str, Any], trace: dict[str, Any] | None, rec: Records,
               expected: dict[str, Any] | None) -> dict[str, Any]:
    cid = req["case_id"]
    issues: dict[str, list[str]] = {"evidence": [], "reasoning": [], "decision": []}
    notes: list[str] = []
    budget = req["budget_usd"] or 0.0

    def parse(col: str) -> Any:
        try:
            v = json.loads(row[col])
        except Exception:
            issues["reasoning"].append(f"{col} is not valid JSON")
            return []
        if col.endswith("_json") and not (isinstance(v, list) and all(isinstance(x, dict) for x in v)):
            issues["reasoning"].append(f"{col} must be an array of objects")
        return v

    allocs = parse("allocations_json")
    metrics = parse("decision_metrics_json")
    creative = parse("creative_recommendations_json")
    comps = parse("comparisons_json")
    refs = parse("evidence_refs_json")
    try:
        unalloc = float(row["unallocated_budget_usd"])
    except Exception:
        unalloc = None
        issues["decision"].append("unallocated_budget_usd is not a number")
    rationale = (row.get("rationale") or "").strip()
    if len(rationale.split()) < 12 or re.search(r"\bplaceholder\b|\bTBD\b|lorem ipsum", rationale, re.I):
        issues["reasoning"].append("rationale is missing, a placeholder, or too short to explain the decision")

    # ---- Decision
    total = sum(float(a.get("allocation_usd") or 0) for a in allocs)
    if total > budget + 1e-6:
        issues["decision"].append(f"allocations ${total:g} exceed budget ${budget:g}")
    if unalloc is not None and abs(total + unalloc - budget) > 0.011:
        issues["decision"].append(f"budget does not reconcile: {total:g} + {unalloc:g} != {budget:g}")
    scope_used: Counter = Counter()
    for a in allocs:
        sid, ad, amt = (a.get("scope") or {}).get("scope_id"), a.get("ad_variant_id"), float(a.get("allocation_usd") or 0)
        sc = rec.scopes.get(sid)
        if not sc or sc["case_id"] != cid:
            issues["decision"].append(f"{ad}@{sid}: scope does not belong to {cid}")
            continue
        scope_used[sid] += amt
        if not sc["eligible"]:
            issues["decision"].append(f"{ad}@{sid}: scope not eligible")
        p = rec.placement(req, sid, ad)
        if not p["exists"]:
            issues["decision"].append(f"{ad}@{sid}: no delivery evidence")
            continue
        if p["outcomes"] in (None, 0):
            issues["decision"].append(f"{ad}@{sid}: no confirmed qualifying outcomes at cutoff")
        if p["meets"] is not True:
            issues["decision"].append(f"{ad}@{sid}: secondary {'unsettled' if p['meets'] is None else str(p['rate']) + '% fails'} at cutoff")
        if p["ad_limit"] is not None and amt > p["ad_limit"] + 1e-6:
            issues["decision"].append(f"{ad}@{sid}: ${amt:g} over ad limit ${p['ad_limit']:g}")
    for sid, used in scope_used.items():
        cap = rec.scopes[sid]["max_spend_usd"]
        if cap is not None and used > cap + 1e-6:
            issues["decision"].append(f"{sid}: ${used:g} over scope cap ${cap:g}")

    # money left on the table: an eligible, passing placement with room while budget remains
    if unalloc and unalloc >= 1:
        for sid, sc in rec.scopes.items():
            if sc["case_id"] != cid or not sc["eligible"] or not sc["max_spend_usd"]:
                continue
            room = sc["max_spend_usd"] - scope_used.get(sid, 0)
            if room < 1:
                continue
            for (s2, ad), _ in rec.by_scope_ad.items():
                if s2 != sid:
                    continue
                p = rec.placement(req, sid, ad)
                funded = sum(float(a["allocation_usd"]) for a in allocs if a.get("ad_variant_id") == ad and (a.get("scope") or {}).get("scope_id") == sid)
                limit_room = (p["ad_limit"] - funded) if p["ad_limit"] is not None else room
                if p["meets"] and p["outcomes"] and limit_room >= 1 and not p["ad_limit_reason"]:
                    notes.append(f"unfunded room: {ad}@{sid} passes and could take ${min(room, limit_room, unalloc):g} more (check request rules)")

    # ---- Reasoning: recompute metric rows
    for m in metrics:
        sid, ad = (m.get("scope") or {}).get("scope_id"), m.get("ad_variant_id")
        p = rec.placement(req, sid, ad)
        if not p["exists"]:
            issues["reasoning"].append(f"metric row {ad}@{sid} has no delivery evidence")
            continue
        prim, sec = m.get("primary") or {}, m.get("secondary") or {}
        if req["objective"] == "cost_per_outcome" and prim.get("status") == "confirmed" and p["cpo"] is not None and prim.get("value") is not None:
            if abs(float(prim["value"]) - p["cpo"]) > 0.011:
                issues["reasoning"].append(f"{ad}@{sid}: CPO {prim['value']} != recomputed {p['cpo']}")
        if sec.get("status") == "confirmed" and p["rate"] is not None and sec.get("value") is not None:
            if abs(float(sec["value"]) - p["rate"]) > 0.011:
                issues["reasoning"].append(f"{ad}@{sid}: secondary {sec['value']} != recomputed {p['rate']}")
        if sec.get("meets_limit") is not None and p["meets"] is not None and sec.get("meets_limit") != p["meets"]:
            issues["reasoning"].append(f"{ad}@{sid}: meets_limit {sec.get('meets_limit')} != recomputed {p['meets']}")

    q = req["question"].lower()
    for c in comps:
        if c.get("status") == "analyzed":
            if c.get("comparison_id") not in rec.ab:
                issues["reasoning"].append(f"analyzed comparison {c.get('comparison_id')} does not exist")
            elif set(c.get("arms") or []) - rec.ab[c["comparison_id"]]:
                issues["reasoning"].append(f"analyzed comparison {c['comparison_id']} cites unknown arms")
            if not c.get("varied"):
                issues["reasoning"].append(f"analyzed comparison {c.get('comparison_id')} does not say what varied between arms")
        elif c.get("status") == "proposed":
            for f in ("arms", "varied", "held_fixed", "decision_rule"):
                if not c.get(f):
                    issues["reasoning"].append(f"proposed test missing {f}")
            if "available_for_test_usd" in c and unalloc is not None and abs(float(c["available_for_test_usd"]) - unalloc) > 0.011:
                notes.append(f"available_for_test_usd {c['available_for_test_usd']} differs from post-rollout balance {unalloc:g}")
            if "estimated_cost_usd" in c and "available_for_test_usd" in c and "fits_budget" in c:
                if bool(c["fits_budget"]) != (float(c["estimated_cost_usd"]) <= float(c["available_for_test_usd"]) + 1e-9):
                    issues["reasoning"].append("fits_budget inconsistent with estimated_cost_usd vs available_for_test_usd")
            if re.search(r"per arm|each arm|per-arm", q) and "estimated_cost_usd" not in c:
                issues["reasoning"].append("request gives per-arm prices but the proposed test has no cost estimate")
    if re.search(r"\bpropose\b|follow-up (a/b )?test|recommend (a|one) .*test|draft a .*test|sketch", q) and not any(c.get("status") == "proposed" for c in comps):
        notes.append("request appears to ask for a proposed test; none given")
    if re.search(r"completed (comparison|test)|finished test|a/b report|both completed arms", q) and not any(c.get("status") == "analyzed" for c in comps):
        notes.append("request refers to a completed comparison; none analyzed")
    for cr in creative:
        if cr.get("source_id") and cr["source_id"] not in rec.ids:
            issues["evidence"].append(f"creative recommendation cites unknown {cr['source_id']}")

    # ---- Evidence
    ids = [str(r.get("source_id")) for r in refs]
    for s in ids:
        if s not in rec.ids and s != cid and not s.startswith("campaign_briefs/") and not s.startswith("campaign_"):
            issues["evidence"].append(f"unknown source_id {s}")
        elif rec.reported_on.get(s, "") > req["as_of"]:
            notes.append(f"cites {s} published after the cutoff")
    if cid not in ids:
        notes.append("request id not cited")
    for a in allocs:
        sid = (a.get("scope") or {}).get("scope_id")
        if sid not in ids:
            issues["evidence"].append(f"funded scope {sid} not cited")

    steps: list[str] = []
    if trace:
        calls = [tc["name"] for t in trace.get("turns", []) for tc in t.get("tool_calls", [])]
        steps = [f"{n}x{k}" for k, n in Counter(calls).items()]
        reqs = (trace.get("dossier_summary") or {}).get("creative_requirements") or []
        checked = {c.get("ad_id") for c in trace.get("creative_checks", [])}
        for a in allocs:
            if any(r["ad_id"] == a.get("ad_variant_id") and r["scope_id"] == (a.get("scope") or {}).get("scope_id") for r in reqs) \
                    and a.get("ad_variant_id") not in checked:
                issues["evidence"].append(f"{a.get('ad_variant_id')} funded without checking its creative requirement")
        if trace.get("fallback"):
            notes.append("agent fell back to the deterministic baseline")
        visual_refs = [cr for cr in creative if cr.get("ad_variant_id") and re.search(
            r"\d{1,2}:\d{2}|\bframe\b|\bshot\b|\bimage\b|\bstill\b|\bvisible\b|\bshows?\b", str(cr.get("reference") or ""), re.I)]
        if visual_refs and "inspect_creative" not in calls and "check_creative_requirement" not in calls:
            notes.append("creative recommendations cite visual details, but no creative was inspected in the trace")
        steps.append(f"submissions={len(trace.get('submissions', []))}")
    else:
        notes.append("no trace found")

    ref_cmp = None
    if expected is not None:
        want = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in json.loads(expected["allocations_json"]))
        got = sorted((a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"), float(a.get("allocation_usd") or 0)) for a in allocs)
        exp_cmp = sorted(c.get("status") for c in json.loads(expected["comparisons_json"]))
        ref_cmp = {
            "allocation_exact": got == want,
            "funded_pairs_match": {g[:2] for g in got} == {w[:2] for w in want},
            "unallocated_match": unalloc is not None and abs(unalloc - float(expected["unallocated_budget_usd"])) < 0.011,
            "comparison_statuses_match": sorted(c.get("status") for c in comps) == exp_cmp,
            "creative_rec_presence_match": bool(creative) == bool(json.loads(expected["creative_recommendations_json"])),
        }
    return {"case_id": cid, "issues": issues, "notes": notes, "steps": steps, "reference": ref_cmp,
            "allocated": total, "unallocated": unalloc, "funded": [(a.get("ad_variant_id"), (a.get("scope") or {}).get("scope_id"), a.get("allocation_usd")) for a in allocs]}


# --------------------------------------------------------------------------- LLM judge
JUDGE_PROMPT = """You review a marketing budget plan produced by an agent. You see the client request, an evidence digest computed from the records at the cutoff, and the plan. Grade strictly:
- evidence (1-5): does the plan rely on the right records (correct scopes, qualifying outcome reports, secondary reports at the cutoff) and cite them?
- reasoning (1-5): do the metrics, comparison findings, creative claims and any proposed test follow from the evidence and answer the request's specific asks (including cost/timing when the request gives them)?
- decision (1-5): does the allocation follow the client's objective and respect eligibility, caps, budget and the secondary limit, leaving unsupported money unallocated?
Caps: allocation_cap_now (scope cap) and ad_limit are the most that can be allocated now. past_delivery_spend is the historical spend behind the evidence; it does not use up either cap (null cap = no scope-level cap).
Return only JSON: {"evidence": n, "reasoning": n, "decision": n, "verdict": "pass"|"flag", "reason": "<=40 words"}"""


def evidence_digest(ds, case_id: str) -> str:
    from agent.evidence import build_candidates
    req = ds.requests[case_id]
    lines = []
    for c in build_candidates(ds, case_id):
        sc = ds.scopes[c.scope_id]
        lines.append(f"{c.ad_id}@{c.scope_id} [{sc['region']}; {sc['audience']}; {sc['channel']}; {sc['os']}; {sc['language']}; {sc['age_band']}] eligible={c.scope_eligible} allocation_cap_now={c.scope_cap} past_delivery_spend={c.spend_usd} outcomes={c.outcomes}({c.outcome_status}) "
                     f"cpo={c.cpo} net={c.net_value} sec={c.secondary.get('numerator')}/{c.secondary.get('denominator')}={c.secondary.get('rate_pct')}%({c.secondary.get('status')}) "
                     f"meets={c.meets_limit} outcome_report={','.join(c.outcome_report_ids)} ad_limit={(c.ad_limit or {}).get('max_spend_usd')} {('limit_reason=' + (c.ad_limit or {}).get('reason', '')[:160]) if c.ad_limit else ''}")
    return "\n".join(lines)


def judge_case(llm, model: str, ds, req: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    from agent.llm import parse_json, text_of
    msg = (f"REQUEST\n{json.dumps({k: req[k] for k in req}, default=str)}\n\nEVIDENCE DIGEST (at cutoff)\n{evidence_digest(ds, req['case_id'])}\n\n"
           f"PLAN\n" + "\n".join(f"{k}: {v}" for k, v in row.items() if k != "case_id"))
    try:
        resp = llm.create(model=model, purpose="judge", case_id=req["case_id"], max_tokens=4000,
                          system=[{"type": "text", "text": JUDGE_PROMPT, "cache_control": {"type": "ephemeral"}}],
                          messages=[{"role": "user", "content": msg}])
        return parse_json(text_of(resp))
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- report
def verdict_of(res: dict[str, Any]) -> str:
    hard = res["issues"]["decision"] + res["issues"]["evidence"] + res["issues"]["reasoning"]
    j = res.get("judge") or {}
    if hard:
        return "FAIL"
    if res["notes"] or j.get("verdict") == "flag" or min(j.get(k, 5) for k in ("evidence", "reasoning", "decision")) <= 2:
        return "WARN"
    return "PASS"


def write_report(path: str, split: str, results: list[dict[str, Any]], output_path: str) -> None:
    counts = Counter(r["verdict"] for r in results)
    lines = [f"# Evaluation report ({split} split)", "",
             f"Plans evaluated: **{len(results)}** from `{os.path.relpath(output_path, REPO)}`.", "",
             "Each case is reviewed from evidence retrieval to the final decision. Deterministic checks recompute every metric from the raw "
             "SQLite records independently of the agent's code; the LLM judge (Claude Haiku 5.5) grades evidence, reasoning and decision "
             "on 1-5 scales. Verdicts: **PASS** = no hard issue, no warning; **WARN** = no hard issue but a soft note or a low/flagged judge "
             "score; **FAIL** = a hard issue (budget, eligibility, caps, limits, unsettled/failing secondary, wrong metric, bad citation).", "",
             "## Summary", "", "| Verdict | Cases |", "| --- | --- |"]
    for v in ("PASS", "WARN", "FAIL"):
        lines.append(f"| {v} | {counts.get(v, 0)} |")
    js = [r["judge"] for r in results if r.get("judge") and "evidence" in r["judge"]]
    if js:
        lines += ["", "| Judge dimension | Mean (1-5) |", "| --- | --- |"]
        for k in ("evidence", "reasoning", "decision"):
            lines.append(f"| {k} | {sum(j[k] for j in js) / len(js):.2f} |")
    refs = [r["reference"] for r in results if r.get("reference")]
    if refs:
        lines += ["", "### Agreement with worked sample plans", "", "| Check | Agreement |", "| --- | --- |"]
        for k in refs[0]:
            lines.append(f"| {k} | {sum(1 for x in refs if x[k])}/{len(refs)} |")
    issue_counts = Counter(i.split(":")[-1].strip()[:60] for r in results for v in r["issues"].values() for i in v)
    if issue_counts:
        lines += ["", "### Most common hard issues", ""] + [f"- {n} x {k}" for k, n in issue_counts.most_common(10)]
    note_counts = Counter(re.sub(r"[\w-]+@[\w-]+|\$[\d.]+|[\d.]+%?", "#", n)[:80] for r in results for n in r["notes"])
    if note_counts:
        lines += ["", "### Most common soft notes", ""] + [f"- {n} x {k}" for k, n in note_counts.most_common(10)]
    lines += ["", "## Per-case verdicts", "",
              "| case_id | verdict | funded (ad@scope $) | unallocated | judge E/R/D | reason | agent steps |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        j = r.get("judge") or {}
        reason_bits = [i for v in r["issues"].values() for i in v] + r["notes"]
        reason = "; ".join(reason_bits[:3]) or (j.get("reason") or "all checks passed")
        if r.get("reference") is not None:
            reason = ("matches worked plan; " if r["reference"]["allocation_exact"] else "differs from worked plan; ") + reason
        funded = ", ".join(f"{a}@{s} ${amt}" for a, s, amt in r["funded"]) or "none"
        jd = f"{j.get('evidence', '-')}/{j.get('reasoning', '-')}/{j.get('decision', '-')}"
        lines.append(f"| {r['case_id']} | {r['verdict']} | {funded} | {r['unallocated']} | {jd} | {reason.replace('|', '/')} | {' '.join(r['steps'])} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=sorted(SPLITS), default="scored")
    ap.add_argument("--output", help="plans CSV to evaluate")
    ap.add_argument("--traces", help="trace directory")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--report", help="markdown report path")
    args = ap.parse_args()

    settings = load_settings()
    output_path = args.output or (os.path.join(REPO, "output.csv") if args.split == "scored" else os.path.join(CODE, "runs", "sample", "output.csv"))
    traces = args.traces or os.path.join(settings.traces_dir, args.split)
    reqs = load_requests(settings.dataset_dir, args.split)
    rec = Records(settings.dataset_dir)
    with open(output_path, newline="", encoding="utf-8") as fh:
        rows = {r["case_id"]: r for r in csv.DictReader(fh)}
    expected = {}
    if args.split == "sample":
        with open(os.path.join(settings.dataset_dir, "sample_output.csv"), newline="", encoding="utf-8") as fh:
            expected = {r["case_id"]: r for r in csv.DictReader(fh)}

    header_ok = list(next(iter(rows.values())).keys()) == ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                                                          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
    missing = [c for c in reqs if c not in rows]
    results = []
    for cid, req in reqs.items():
        if cid not in rows:
            results.append({"case_id": cid, "issues": {"evidence": [], "reasoning": [], "decision": ["no plan in output"]}, "notes": [], "steps": [],
                            "reference": None, "funded": [], "unallocated": None})
            continue
        tp = os.path.join(traces, f"{cid}.json")
        trace = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else None
        results.append(check_case(req, rows[cid], trace, rec, expected.get(cid)))

    if not args.no_judge:
        from agent.data import Dataset
        from agent.llm import LLMClient
        ds = Dataset(settings.dataset_dir)
        llm = LLMClient(settings, os.path.join(CODE, "runs", args.split, "judge_usage.jsonl"))
        with ThreadPoolExecutor(max_workers=settings.workers) as pool:
            futs = {r["case_id"]: pool.submit(judge_case, llm, settings.judge_model, ds, reqs[r["case_id"]], rows[r["case_id"]])
                    for r in results if r["case_id"] in rows}
            for r in results:
                if r["case_id"] in futs:
                    r["judge"] = futs[r["case_id"]].result()
    for r in results:
        r["verdict"] = verdict_of(r)

    report = args.report or os.path.join(HERE, "evaluation.md" if args.split == "scored" else f"evaluation_{args.split}.md")
    write_report(report, args.split, results, output_path)
    json.dump({"header_ok": header_ok, "missing_cases": missing, "results": results},
              open(os.path.join(HERE, f"eval_results_{args.split}.json"), "w"), indent=1, default=str)
    c = Counter(r["verdict"] for r in results)
    print(f"header_ok={header_ok} missing={len(missing)} PASS={c['PASS']} WARN={c['WARN']} FAIL={c['FAIL']} -> {report}")
    refs = [r["reference"] for r in results if r.get("reference")]
    if refs:
        print("reference agreement:", {k: f"{sum(1 for x in refs if x[k])}/{len(refs)}" for k in refs[0]})


if __name__ == "__main__":
    main()
