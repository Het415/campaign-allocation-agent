"""Constraint-aware budget allocator used as a tool by the planning model.

The model decides *which* candidates are admissible and *how* to rank them
(from the request text); this module does the arithmetic exactly: it walks the
ranked list and gives each placement the most it can take under the remaining
budget, the scope cap, the ad's own limit, any extra shared caps, and optional
fixed-block rules.
"""

from __future__ import annotations

import math
from typing import Any

from .evidence import Candidate, r2

RANKINGS = {
    "cost_per_outcome": lambda c: (c.cpo if c.cpo is not None else math.inf, c.scope_id, c.ad_id),
    "outcomes_per_usd": lambda c: (-(c.outcomes or 0) / c.spend_usd if c.spend_usd else 0, c.scope_id, c.ad_id),
    "net_value_per_usd": lambda c: (-(c.net_value_per_usd if c.net_value_per_usd is not None else -math.inf), c.scope_id, c.ad_id),
    "net_value": lambda c: (-(c.net_value if c.net_value is not None else -math.inf), c.scope_id, c.ad_id),
    "outcomes": lambda c: (-(c.outcomes or 0), c.scope_id, c.ad_id),
}

DEFAULT_RANKING = {
    "cost_per_outcome": "cost_per_outcome",
    "max_confirmed_outcomes": "outcomes_per_usd",
    "net_value": "net_value_per_usd",
}


def allocate(
    candidates: list[Candidate],
    budget: float,
    objective: str,
    *,
    ranking: str | None = None,
    include: list[dict[str, str]] | None = None,
    exclude: list[dict[str, str]] | None = None,
    exclude_scopes: list[str] | None = None,
    allow_unfundable: list[dict[str, str]] | None = None,
    cap_overrides: list[dict[str, Any]] | None = None,
    shared_caps: list[dict[str, Any]] | None = None,
    min_outcomes: int | None = None,
    one_ad_per_scope: bool = False,
    max_placements: int | None = None,
    fixed_blocks: list[dict[str, Any]] | None = None,
    whole_dollars: bool = True,
) -> dict[str, Any]:
    """Greedy fill in rank order. Returns allocations plus a step-by-step log."""
    ranking = ranking or DEFAULT_RANKING.get(objective, "cost_per_outcome")
    key = RANKINGS[ranking]
    excl = {(e.get("ad_id"), e.get("scope_id")) for e in (exclude or [])}
    allow = {(e.get("ad_id"), e.get("scope_id")) for e in (allow_unfundable or [])}
    incl = {(e.get("ad_id"), e.get("scope_id")) for e in (include or [])}
    xs = set(exclude_scopes or [])
    caps = {(o.get("ad_id"), o.get("scope_id")): float(o["max_usd"]) for o in (cap_overrides or []) if o.get("ad_id")}
    scope_caps = {o["scope_id"]: float(o["max_usd"]) for o in (cap_overrides or []) if not o.get("ad_id") and o.get("scope_id")}

    log: list[str] = []
    pool = []
    for c in candidates:
        k = (c.ad_id, c.scope_id)
        if incl and k not in incl:
            continue
        if k in excl or c.scope_id in xs:
            log.append(f"skip {c.ad_id}@{c.scope_id}: excluded by planner")
            continue
        if not c.fundable and k not in allow:
            log.append(f"skip {c.ad_id}@{c.scope_id}: {'; '.join(c.blockers)}")
            continue
        if min_outcomes is not None and (c.outcomes or 0) < min_outcomes:
            log.append(f"skip {c.ad_id}@{c.scope_id}: {c.outcomes} outcomes < required {min_outcomes}")
            continue
        pool.append(c)
    pool.sort(key=key)

    remaining = float(budget)
    scope_used: dict[str, float] = {}
    ad_used: dict[tuple[str, str], float] = {}
    shared_used = [0.0 for _ in (shared_caps or [])]
    allocations: list[dict[str, Any]] = []
    blocks = {(b.get("ad_id"), b.get("scope_id")): float(b["amount_usd"]) for b in (fixed_blocks or [])}

    for c in pool:
        if remaining <= 0:
            log.append(f"stop: budget exhausted before {c.ad_id}@{c.scope_id}")
            break
        if max_placements is not None and len(allocations) >= max_placements:
            log.append(f"stop: max_placements={max_placements} reached")
            break
        if one_ad_per_scope and c.scope_id in scope_used:
            log.append(f"skip {c.ad_id}@{c.scope_id}: scope already funded (one ad per scope)")
            continue
        room = []
        scap = scope_caps.get(c.scope_id, c.scope_cap)
        if scap is not None:
            room.append(("scope cap", scap - scope_used.get(c.scope_id, 0.0)))
        k = (c.ad_id, c.scope_id)
        acap = caps.get(k)
        if acap is None and c.ad_limit and c.ad_limit.get("max_spend_usd") is not None:
            acap = float(c.ad_limit["max_spend_usd"])
        if acap is not None:
            room.append(("ad limit", acap - ad_used.get(k, 0.0)))
        for i, sc in enumerate(shared_caps or []):
            ads, scopes = set(sc.get("ad_ids") or []), set(sc.get("scope_ids") or [])
            if (not ads or c.ad_id in ads) and (not scopes or c.scope_id in scopes):
                room.append((sc.get("label", f"shared cap {i}"), float(sc["max_usd"]) - shared_used[i]))
        room.append(("budget", remaining))
        binding, amount = min(room, key=lambda x: x[1])
        if whole_dollars:
            amount = math.floor(amount + 1e-9)
        if k in blocks:
            if blocks[k] > amount + 1e-9:
                log.append(f"skip {c.ad_id}@{c.scope_id}: fixed block ${blocks[k]:g} exceeds room ${amount:g} ({binding})")
                continue
            amount, binding = blocks[k], "fixed block"
        if amount <= 0:
            log.append(f"skip {c.ad_id}@{c.scope_id}: no room ({binding})")
            continue
        amount = r2(amount)
        allocations.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": _num(amount)})
        remaining -= amount
        scope_used[c.scope_id] = scope_used.get(c.scope_id, 0.0) + amount
        ad_used[k] = ad_used.get(k, 0.0) + amount
        for i, sc in enumerate(shared_caps or []):
            ads, scopes = set(sc.get("ad_ids") or []), set(sc.get("scope_ids") or [])
            if (not ads or c.ad_id in ads) and (not scopes or c.scope_id in scopes):
                shared_used[i] += amount
        metric = {"cost_per_outcome": f"CPO ${c.cpo}", "outcomes_per_usd": f"{c.outcomes} outcomes on ${c.spend_usd}",
                  "net_value_per_usd": f"net/$ {c.net_value_per_usd}", "net_value": f"net ${c.net_value}",
                  "outcomes": f"{c.outcomes} outcomes"}[ranking]
        log.append(f"fund {c.ad_id}@{c.scope_id} ${amount:g} ({metric}); bound by {binding}")

    total = r2(sum(a["allocation_usd"] for a in allocations))
    return {
        "ranking": ranking,
        "allocations": allocations,
        "allocated_usd": _num(total),
        "unallocated_budget_usd": _num(r2(budget - total)),
        "log": log,
        "headroom": _headroom(candidates, allocations, scope_caps, caps),
    }


def _headroom(candidates: list[Candidate], allocations: list[dict[str, Any]], scope_caps: dict, caps: dict) -> list[dict[str, Any]]:
    """For each funded placement, how much more it could absorb if budget were added."""
    used: dict[str, float] = {}
    for a in allocations:
        used[a["scope"]["scope_id"]] = used.get(a["scope"]["scope_id"], 0.0) + a["allocation_usd"]
    out = []
    by_key = {(c.ad_id, c.scope_id): c for c in candidates}
    for a in allocations:
        c = by_key[(a["ad_variant_id"], a["scope"]["scope_id"])]
        scap = scope_caps.get(c.scope_id, c.scope_cap)
        acap = caps.get((c.ad_id, c.scope_id)) or (c.ad_limit or {}).get("max_spend_usd")
        rooms = []
        if scap is not None:
            rooms.append(scap - used[c.scope_id])
        if acap is not None:
            rooms.append(acap - a["allocation_usd"])
        out.append({"ad_variant_id": c.ad_id, "scope_id": c.scope_id, "extra_room_usd": _num(r2(min(rooms))) if rooms else None})
    return out


def _num(x: float | None) -> float | int | None:
    if x is None:
        return None
    return int(x) if float(x).is_integer() else x
