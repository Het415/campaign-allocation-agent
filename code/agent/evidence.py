"""Evidence engine: turns raw records into decision-ready facts for one case.

Rules applied here are the published contract, not case answers:
  * only records with reported_on <= as_of are visible (ad limits also need
    effective_on <= as_of);
  * the controlling outcome report for a delivery is the latest visible report
    of the request's success_event that is not an operational dashboard export;
  * the secondary metric is the latest visible report of the request's
    secondary_metric (pending when its numerator is still null);
  * an ad limit replaces earlier ones for the same scope and ad once effective.

Every figure keeps the IDs of the records it came from so the planner can cite
them and the evaluator can recompute them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .data import Dataset, Row

NON_QUALIFYING_MARKERS = ("dashboard", "operational", "placeholder")


def r2(x: float | None) -> float | None:
    return None if x is None else round(x + 0.0, 2)


def visible(row: Row, as_of: str) -> bool:
    return row["reported_on"] <= as_of


def is_non_qualifying_definition(definition: str | None) -> bool:
    if not definition:
        return False
    d = definition.lower()
    return any(m in d for m in NON_QUALIFYING_MARKERS)


def meets(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return None


@dataclass
class OutcomeFact:
    count: int | None
    status: str  # confirmed | pending | unavailable
    report_id: str | None
    reported_on: str | None
    settles_on: str | None
    definition: str | None
    ignored: list[dict[str, Any]] = field(default_factory=list)  # visible but non-controlling
    hidden: list[dict[str, Any]] = field(default_factory=list)  # published after as_of


@dataclass
class SecondaryFact:
    numerator: int | None
    denominator: int | None
    rate_pct: float | None
    status: str  # confirmed | pending | unavailable
    report_id: str | None
    reported_on: str | None
    settles_on: str | None
    window_days: int | None
    meets_limit: bool | None
    other_metrics: list[dict[str, Any]] = field(default_factory=list)
    hidden: list[dict[str, Any]] = field(default_factory=list)


def outcome_fact(ds: Dataset, delivery_id: str, event: str, as_of: str) -> OutcomeFact:
    reports = sorted(
        (o for o in ds.outcomes_by_delivery.get(delivery_id, []) if o["event"] == event),
        key=lambda o: (o["reported_on"], o["report_id"]),
    )
    vis = [o for o in reports if visible(o, as_of)]
    hidden = [_brief_outcome(o) for o in reports if not visible(o, as_of)]
    controlling = [o for o in vis if not is_non_qualifying_definition(o.get("measurement_definition"))]
    ignored = [_brief_outcome(o) for o in vis if is_non_qualifying_definition(o.get("measurement_definition"))]
    if not controlling:
        return OutcomeFact(None, "unavailable", None, None, None, None, ignored, hidden)
    last = controlling[-1]
    ignored += [_brief_outcome(o) | {"note": "superseded by later report"} for o in controlling[:-1]]
    if last["count"] is None:
        return OutcomeFact(None, "pending", last["report_id"], last["reported_on"], last.get("settles_on"),
                           last.get("measurement_definition"), ignored, hidden)
    return OutcomeFact(last["count"], "confirmed", last["report_id"], last["reported_on"], None,
                       last.get("measurement_definition"), ignored, hidden)


def _brief_outcome(o: Row) -> dict[str, Any]:
    return {k: o.get(k) for k in ("report_id", "event", "count", "reported_on", "settles_on", "measurement_definition") if o.get(k) is not None}


def secondary_fact(ds: Dataset, delivery_id: str, metric: str, as_of: str, operator: str, limit: float | None) -> SecondaryFact:
    rows = ds.secondaries_by_delivery.get(delivery_id, [])
    same = sorted((s for s in rows if s["metric"] == metric), key=lambda s: (s["reported_on"], s["report_id"]))
    others = [
        {k: s.get(k) for k in ("report_id", "metric", "numerator", "denominator", "window_days", "reported_on")}
        for s in rows if s["metric"] != metric and visible(s, as_of)
    ]
    vis = [s for s in same if visible(s, as_of)]
    hidden = [{k: s.get(k) for k in ("report_id", "numerator", "denominator", "reported_on", "settles_on")} for s in same if not visible(s, as_of)]
    if not vis:
        return SecondaryFact(None, None, None, "unavailable", None, None, None, None, None, others, hidden)
    s = vis[-1]
    if s["numerator"] is None:
        return SecondaryFact(None, s["denominator"], None, "pending", s["report_id"], s["reported_on"], s.get("settles_on"),
                             s["window_days"], None, others, hidden)
    if not s["denominator"]:
        return SecondaryFact(s["numerator"], s["denominator"], None, "unavailable", s["report_id"], s["reported_on"], None,
                             s["window_days"], None, others, hidden)
    rate = 100.0 * s["numerator"] / s["denominator"]
    return SecondaryFact(s["numerator"], s["denominator"], r2(rate), "confirmed", s["report_id"], s["reported_on"], None,
                         s["window_days"], meets(rate, operator, limit), others, hidden)


def active_limits(ds: Dataset, scope_id: str, as_of: str) -> dict[str, dict[str, Any]]:
    """Per ad: the limit in force at as_of plus the history the planner may need to explain."""
    by_ad: dict[str, list[Row]] = defaultdict(list)
    for lim in ds.limits_by_scope.get(scope_id, []):
        by_ad[lim["ad_id"]].append(lim)
    out: dict[str, dict[str, Any]] = {}
    for ad_id, lims in by_ad.items():
        lims = sorted(lims, key=lambda l: (l["effective_on"], l["reported_on"], l["limit_id"]))
        in_force = [l for l in lims if l["effective_on"] <= as_of and l["reported_on"] <= as_of]
        current = in_force[-1] if in_force else None
        out[ad_id] = {
            "active": _brief_limit(current) if current else None,
            "superseded": [_brief_limit(l) for l in in_force[:-1]],
            "not_yet_visible": [_brief_limit(l) for l in lims if l not in in_force],
        }
    return out


def _brief_limit(l: Row) -> dict[str, Any]:
    return {k: l.get(k) for k in ("limit_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "reason") if l.get(k) is not None}


def latest_funnel(ds: Dataset, delivery_id: str, success_event: str, as_of: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for o in sorted(ds.outcomes_by_delivery.get(delivery_id, []), key=lambda o: (o["reported_on"], o["report_id"])):
        if o["event"] == success_event or not visible(o, as_of):
            continue
        out[o["event"]] = _brief_outcome(o) | {"stage": o["stage"]}
    return out


def segments_for(ds: Dataset, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
    segs = sorted(ds.segments_by_delivery.get(delivery_id, []), key=lambda s: s["segment_start_ms"])
    out = []
    for s in segs:
        start = s["playbacks_at_start"]
        out.append({
            "segment_report_id": s["segment_report_id"],
            "window": f"{_ts(s['segment_start_ms'])}–{_ts(s['segment_end_ms'])}",
            "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
            "playbacks_at_start": start, "playbacks_at_end": s["playbacks_at_end"],
            "retention_pct": r2(100.0 * s["playbacks_at_end"] / start) if start else None,
            "cta_clicks": s["cta_clicks"],
            "cta_clicks_per_100_playbacks": r2(100.0 * s["cta_clicks"] / start) if start and s["cta_clicks"] is not None else None,
            "reported_on": s["reported_on"],
            "visible": visible(s, as_of),
        })
    return out


def _ts(ms: int) -> str:
    sec = ms / 1000.0
    m, s = divmod(sec, 60)
    if abs(s - round(s)) < 1e-6:
        return f"{int(m):02d}:{int(round(s)):02d}"
    return f"{int(m):02d}:{s:05.2f}"


# --------------------------------------------------------------------------- candidates
@dataclass
class Candidate:
    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    spend_usd: float
    impressions: int
    clicks: int
    outcomes: int | None
    outcome_status: str
    outcome_report_ids: list[str]
    outcome_settles_on: str | None
    cpo: float | None
    secondary: dict[str, Any]
    meets_limit: bool | None
    scope_eligible: bool
    scope_cap: float | None
    ad_limit: dict[str, Any] | None
    value_per_outcome: float | None = None
    net_value: float | None = None
    net_value_per_usd: float | None = None
    fundable: bool = False
    blockers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if v is not None and v != []}
        return d


def build_candidates(ds: Dataset, case_id: str, value_per_outcome: dict[str, float] | None = None) -> list[Candidate]:
    req = ds.requests[case_id]
    as_of = req["as_of"]
    ev, metric = req["success_event"], req["secondary_metric"]
    op, lim = req["secondary_operator"], req["secondary_limit_pct"]
    cands: list[Candidate] = []
    for scope in sorted(ds.scopes_by_case.get(case_id, []), key=lambda s: s["scope_id"]):
        limits = active_limits(ds, scope["scope_id"], as_of)
        by_ad: dict[str, list[Row]] = defaultdict(list)
        for d in ds.deliveries_by_scope.get(scope["scope_id"], []):
            by_ad[d["ad_id"]].append(d)
        for ad_id, dels in sorted(by_ad.items()):
            dels = sorted(dels, key=lambda d: d["delivery_id"])
            ofs = [outcome_fact(ds, d["delivery_id"], ev, as_of) for d in dels]
            sfs = [secondary_fact(ds, d["delivery_id"], metric, as_of, op, lim) for d in dels]
            spend = sum(d["spend_usd"] for d in dels)
            if all(o.status == "confirmed" for o in ofs):
                outcomes, ostatus = sum(o.count for o in ofs), "confirmed"
            elif any(o.status == "pending" for o in ofs):
                outcomes, ostatus = None, "pending"
            else:
                outcomes, ostatus = None, "unavailable"
            sec = _pool_secondary(sfs, op, lim)
            cpo = r2(spend / outcomes) if outcomes else None
            alim = limits.get(ad_id, {}).get("active")
            c = Candidate(
                ad_id=ad_id, scope_id=scope["scope_id"], delivery_ids=[d["delivery_id"] for d in dels],
                spend_usd=r2(spend), impressions=sum(d["impressions"] for d in dels), clicks=sum(d["clicks"] for d in dels),
                outcomes=outcomes, outcome_status=ostatus,
                outcome_report_ids=[o.report_id for o in ofs if o.report_id],
                outcome_settles_on=max((o.settles_on for o in ofs if o.settles_on), default=None),
                cpo=cpo, secondary=sec, meets_limit=sec.get("meets_limit"),
                scope_eligible=bool(scope["eligible"]), scope_cap=scope["max_spend_usd"], ad_limit=alim,
            )
            vpo = (value_per_outcome or {}).get(ad_id)
            if vpo is None:
                vpo = req.get("outcome_value_usd")
            if vpo is not None and outcomes is not None:
                inc = req.get("incentive_cost_usd") or 0.0
                c.value_per_outcome = vpo
                c.net_value = r2(outcomes * (vpo - inc) - spend)
                c.net_value_per_usd = r2(c.net_value / spend) if spend else None
            c.blockers = _blockers(c)
            c.fundable = not c.blockers
            cands.append(c)
    return cands


def _pool_secondary(sfs: list[SecondaryFact], op: str, lim: float | None) -> dict[str, Any]:
    if len(sfs) == 1:
        s = sfs[0]
        return {k: v for k, v in s.__dict__.items() if v is not None and v != []}
    if any(s.status == "pending" for s in sfs):
        return {"status": "pending", "report_ids": [s.report_id for s in sfs if s.report_id],
                "settles_on": max((s.settles_on for s in sfs if s.settles_on), default=None), "meets_limit": None}
    if any(s.status == "unavailable" for s in sfs):
        return {"status": "unavailable", "report_ids": [s.report_id for s in sfs if s.report_id], "meets_limit": None}
    num = sum(s.numerator for s in sfs)
    den = sum(s.denominator for s in sfs)
    rate = 100.0 * num / den if den else None
    return {"numerator": num, "denominator": den, "rate_pct": r2(rate), "status": "confirmed" if den else "unavailable",
            "report_ids": [s.report_id for s in sfs], "meets_limit": meets(rate, op, lim), "pooled": True}


def _blockers(c: Candidate) -> list[str]:
    b = []
    if not c.scope_eligible:
        b.append("scope not eligible")
    elif c.scope_cap is not None and c.scope_cap <= 0:
        b.append("scope cap is $0")
    if c.outcome_status != "confirmed":
        b.append(f"primary outcome {c.outcome_status}" + (f" (settles {c.outcome_settles_on})" if c.outcome_settles_on else ""))
    elif not c.outcomes:
        b.append("zero confirmed outcomes")
    sec = c.secondary
    if sec.get("status") != "confirmed":
        b.append(f"secondary {sec.get('status')}" + (f" (settles {sec['settles_on']})" if sec.get("settles_on") else ""))
    elif c.meets_limit is False:
        b.append(f"secondary {sec.get('rate_pct')}% fails limit")
    if c.ad_limit is not None and not (c.ad_limit.get("max_spend_usd") or 0) > 0:
        b.append("ad limit is $0")
    return b


def peer_evidence(ds: Dataset, campaign_id: str, as_of: str) -> list[dict[str, Any]]:
    out = []
    for ad in ds.peer_ads(campaign_id):
        for d in ds.deliveries_for_ad(ad["ad_id"]):
            scope = ds.scopes.get(d["scope_id"], {})
            outs = [
                _brief_outcome(o) | {"stage": o["stage"], "visible": visible(o, as_of)}
                for o in sorted(ds.outcomes_by_delivery.get(d["delivery_id"], []), key=lambda o: o["reported_on"])
            ]
            secs = [
                {k: s.get(k) for k in ("report_id", "metric", "numerator", "denominator", "window_days", "reported_on")} | {"visible": visible(s, as_of)}
                for s in ds.secondaries_by_delivery.get(d["delivery_id"], [])
            ]
            out.append({
                "ad_id": ad["ad_id"], "brand": ad["brand"], "delivery_id": d["delivery_id"], "delivery_date": d["delivery_date"],
                "scope": {k: scope.get(k) for k in ("scope_id", "country", "region", "audience", "platform", "channel", "os", "language", "age_band")},
                "impressions": d["impressions"], "clicks": d["clicks"], "interactions": d["interactions"], "video_starts": d["video_starts"],
                "spend_usd": d["spend_usd"], "reports": outs, "secondary_reports": secs,
            })
    return out
