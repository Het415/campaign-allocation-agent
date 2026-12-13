"""Builds the case dossier the planner starts from: request, brief, scopes,
per-placement metrics at the cutoff, limits, comparisons, video segments,
peers, and a baseline allocation it can accept or revise."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from .creative import media_format
from .data import Dataset
from .evidence import (Candidate, active_limits, build_candidates, latest_funnel, meets, outcome_fact, peer_evidence,
                       r2, secondary_fact, segments_for)
from .planner import allocate

CREATIVE_REQ_HINTS = ("slot", "requires", "must", "visible", "frame", "shot", "footage", "caption", "copy", "image",
                      "label", "finish", "screen", "show")


def has_creative_requirement(reason: str | None) -> bool:
    if not reason:
        return False
    r = reason.lower()
    return any(h in r for h in CREATIVE_REQ_HINTS) and ("handoff" in r or "slot" in r or "requires" in r or "must" in r)


def ab_tests_for_case(ds: Dataset, case_id: str) -> list[dict[str, Any]]:
    req = ds.requests[case_id]
    as_of = req["as_of"]
    dels = {d["delivery_id"] for s in ds.scopes_by_case.get(case_id, []) for d in ds.deliveries_by_scope.get(s["scope_id"], [])}
    comps = sorted({r["comparison_id"] for d in dels for r in ds.ab_by_delivery.get(d, [])})
    return [analyze_comparison(ds, cid, req) for cid in comps]


def analyze_comparison(ds: Dataset, comparison_id: str, req: dict[str, Any]) -> dict[str, Any]:
    as_of = req["as_of"]
    rows = ds.ab_by_comparison.get(comparison_id, [])
    arms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        arms[r["arm_id"]].append(r)
    out_arms = []
    for arm_id, rs in sorted(arms.items()):
        dels = [ds.deliveries[r["delivery_id"]] for r in rs]
        ofs = [outcome_fact(ds, d["delivery_id"], req["success_event"], as_of) for d in dels]
        sfs = [secondary_fact(ds, d["delivery_id"], req["secondary_metric"], as_of, req["secondary_operator"], req["secondary_limit_pct"]) for d in dels]
        spend = sum(d["spend_usd"] for d in dels)
        outcomes = sum(o.count for o in ofs) if all(o.status == "confirmed" for o in ofs) else None
        if all(s.status == "confirmed" for s in sfs):
            num, den = sum(s.numerator for s in sfs), sum(s.denominator for s in sfs)
            rate = 100.0 * num / den if den else None
            sec = {"numerator": num, "denominator": den, "rate_pct": r2(rate), "status": "confirmed" if den else "unavailable",
                   "meets_limit": meets(rate, req["secondary_operator"], req["secondary_limit_pct"])}
        else:
            sec = {"status": "pending" if any(s.status == "pending" for s in sfs) else "unavailable",
                   "settles_on": max((s.settles_on for s in sfs if s.settles_on), default=None), "meets_limit": None}
        sec["report_ids"] = [s.report_id for s in sfs if s.report_id]
        ads = sorted({d["ad_id"] for d in dels})
        out_arms.append({
            "arm_id": arm_id,
            "delivery_ids": [d["delivery_id"] for d in dels],
            "ad_ids": ads,
            "scope_ids": sorted({d["scope_id"] for d in dels}),
            "spend_usd": r2(spend),
            "impressions": sum(d["impressions"] for d in dels),
            "clicks": sum(d["clicks"] for d in dels),
            "outcomes": outcomes,
            "outcome_status": "confirmed" if outcomes is not None else ("pending" if any(o.status == "pending" for o in ofs) else "unavailable"),
            "outcome_report_ids": [o.report_id for o in ofs if o.report_id],
            "cpo": r2(spend / outcomes) if outcomes else None,
            "secondary": sec,
            "assignment_method": rs[0]["assignment_method"],
            "changed_element": rs[0]["changed_element"],
            "held_fixed": rs[0]["held_fixed"],
            "reported_on": rs[0]["reported_on"],
            "visible_at_cutoff": rs[0]["reported_on"] <= as_of,
        })
    # What actually differs between the arms' ads (catalog facts, not claims).
    ad_sets = [a["ad_ids"] for a in out_arms]
    diffs = {}
    if len(out_arms) == 2 and len(ad_sets[0]) == 1 and len(ad_sets[1]) == 1:
        a, b = ds.ads[ad_sets[0][0]], ds.ads[ad_sets[1][0]]
        for f in ("ad_copy", "cta", "media_path"):
            if (a[f] or "") != (b[f] or ""):
                diffs[f] = {out_arms[0]["arm_id"]: a[f] or None, out_arms[1]["arm_id"]: b[f] or None}
        wins = []
        for arm in out_arms:
            segs = [s for d in arm["delivery_ids"] for s in ds.segments_by_delivery.get(d, [])]
            wins.append((min(s["segment_start_ms"] for s in segs), max(s["segment_end_ms"] for s in segs)) if segs else None)
        if wins[0] != wins[1] and (wins[0] or wins[1]):
            diffs["played_window_ms"] = {out_arms[0]["arm_id"]: wins[0], out_arms[1]["arm_id"]: wins[1]}
        aud = [tuple(sorted({json.dumps({k: ds.scopes[s].get(k) for k in ("region", "audience", "platform", "channel", "os", "language", "age_band")}) for s in arm["scope_ids"]})) for arm in out_arms]
        if aud[0] != aud[1]:
            diffs["scope"] = {out_arms[0]["arm_id"]: [json.loads(x) for x in aud[0]], out_arms[1]["arm_id"]: [json.loads(x) for x in aud[1]]}
    return {"comparison_id": comparison_id, "arms": out_arms, "catalog_differences_between_arms": diffs}


def baseline_plan(ds: Dataset, case_id: str, cands: list[Candidate] | None = None) -> dict[str, Any]:
    req = ds.requests[case_id]
    cands = cands if cands is not None else build_candidates(ds, case_id)
    return allocate(cands, req["budget_usd"] or 0.0, req["objective"])


def build_dossier(ds: Dataset, case_id: str) -> dict[str, Any]:
    req = ds.requests[case_id]
    as_of = req["as_of"]
    cands = build_candidates(ds, case_id)
    scopes = sorted(ds.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"])
    brief = ds.brief(req["campaign_id"])

    limits_out = []
    creative_reqs = []
    for s in scopes:
        for ad_id, info in sorted(active_limits(ds, s["scope_id"], as_of).items()):
            entry = {"scope_id": s["scope_id"], "ad_id": ad_id, **info}
            limits_out.append(entry)
            act = info["active"]
            if act and has_creative_requirement(act.get("reason")):
                creative_reqs.append({"scope_id": s["scope_id"], "ad_id": ad_id, "limit_id": act["limit_id"], "requirement": act["reason"]})

    deliveries = []
    for s in scopes:
        for d in sorted(ds.deliveries_by_scope.get(s["scope_id"], []), key=lambda d: d["delivery_id"]):
            of = outcome_fact(ds, d["delivery_id"], req["success_event"], as_of)
            sf = secondary_fact(ds, d["delivery_id"], req["secondary_metric"], as_of, req["secondary_operator"], req["secondary_limit_pct"])
            item = {
                "delivery_id": d["delivery_id"], "scope_id": s["scope_id"], "ad_id": d["ad_id"], "delivery_date": d["delivery_date"],
                "impressions": d["impressions"], "clicks": d["clicks"], "interactions": d["interactions"],
                "video_starts": d["video_starts"], "spend_usd": d["spend_usd"],
                "funnel": latest_funnel(ds, d["delivery_id"], req["success_event"], as_of),
            }
            if of.ignored:
                item["non_controlling_outcome_reports"] = of.ignored
            if of.hidden:
                item["outcome_reports_after_cutoff"] = of.hidden
            if sf.hidden:
                item["secondary_reports_after_cutoff"] = sf.hidden
            if sf.other_metrics:
                item["other_secondary_metrics"] = sf.other_metrics
            segs = segments_for(ds, d["delivery_id"], as_of)
            if segs:
                item["video_segments"] = segs
            deliveries.append(item)

    ads_used = sorted({c.ad_id for c in cands})
    creatives = []
    for a in ads_used:
        ad = ds.ads[a]
        creatives.append({"ad_id": a, "ad_copy": ad["ad_copy"], "cta": ad["cta"] or None,
                          "format": media_format(ad["media_path"]),
                          "media_path": ad["media_path"] or None})
    peers = peer_evidence(ds, req["campaign_id"], as_of)
    peer_ads = [{"ad_id": a["ad_id"], "brand": a["brand"], "ad_copy": a["ad_copy"], "cta": a["cta"] or None,
                 "media_path": a["media_path"] or None} for a in ds.peer_ads(req["campaign_id"])]

    return {
        "request": {k: req[k] for k in req},
        "brief": brief["text"] if brief else None,
        "brief_source": brief["file"] if brief else None,
        "scopes": scopes,
        "candidates": [c.as_dict() for c in cands],
        "ad_limits": limits_out,
        "creative_requirements_to_verify": creative_reqs,
        "deliveries": deliveries,
        "comparisons": ab_tests_for_case(ds, case_id),
        "creatives": creatives,
        "peer_ads": peer_ads,
        "peer_deliveries": [{k: p[k] for k in ("ad_id", "brand", "delivery_id", "delivery_date", "scope", "impressions", "clicks", "spend_usd")} for p in peers],
        "baseline_allocation": baseline_plan(ds, case_id, cands),
    }


def render_dossier(d: dict[str, Any]) -> str:
    """Compact text rendering (JSON per section) to keep tokens down."""
    def j(x: Any) -> str:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"), default=str)

    req = d["request"]
    parts = [
        "## REQUEST\n" + j(req),
        "## CAMPAIGN BRIEF (" + str(d["brief_source"]) + ")\n" + (d["brief"] or "(missing)"),
        "## CASE SCOPES (eligible=1 scopes are bookable unless max_spend_usd is 0; max_spend_usd is the scope's total cap across ads; null means no scope-level cap, so ad limits and budget bind)\n"
        + "\n".join(j(s) for s in d["scopes"]),
        "## PLACEMENT CANDIDATES — metrics at the cutoff, one row per ad x scope (cpo=spend/qualifying outcomes; "
        "blockers explain why the default rules would not fund it)\n" + "\n".join(j(c) for c in d["candidates"]),
        "## AD LIMITS per scope x ad (active = in force at as_of; superseded/not_yet_visible do not apply)\n"
        + ("\n".join(j(l) for l in d["ad_limits"]) or "(none)"),
        "## CREATIVE REQUIREMENTS THAT MUST BE VERIFIED before funding (call check_creative_requirement)\n"
        + ("\n".join(j(c) for c in d["creative_requirements_to_verify"]) or "(none)"),
        "## DELIVERIES (funnel counts, non-controlling and after-cutoff reports, video segments)\n"
        + "\n".join(j(x) for x in d["deliveries"]),
        "## COMPLETED COMPARISONS (A/B) involving this case's deliveries\n" + ("\n".join(j(c) for c in d["comparisons"]) or "(none)"),
        "## CLIENT CREATIVES (call inspect_creative for the visual description / timeline)\n" + "\n".join(j(c) for c in d["creatives"]),
        "## PEER ADS for this campaign (benchmarks only when goal, audience and measurement window are comparable)\n"
        + ("\n".join(j(p) for p in d["peer_ads"]) or "(none)")
        + ("\nPeer deliveries:\n" + "\n".join(j(p) for p in d["peer_deliveries"]) if d["peer_deliveries"] else ""),
        "## BASELINE ALLOCATION (default rules only: fund confirmed placements that pass the secondary limit, best "
        "primary metric first, within scope caps, active ad limits and budget). It does NOT read the request text or "
        "verify creative requirements — revise it when the request or the creative evidence says otherwise.\n"
        + j(d["baseline_allocation"]),
    ]
    return "\n\n".join(parts)
