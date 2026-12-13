"""Read-only access to the challenge dataset.

Every table is small (a few thousand rows), so the whole corpus is loaded into
memory once and indexed by the keys the tools need. Nothing here interprets the
data; interpretation (cutoffs, controlling reports, limits) lives in evidence.py.
"""

from __future__ import annotations

import csv
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

Row = dict[str, Any]


def _rows(path: str, table: str) -> list[Row]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


def _num(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


@dataclass
class Dataset:
    root: str
    requests: dict[str, Row] = field(default_factory=dict)
    request_source: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        r = self.root
        for name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
            path = os.path.join(r, name)
            if not os.path.exists(path):
                continue
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    for key in ("budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"):
                        row[key] = _num(row.get(key))
                    self.requests[row["case_id"]] = row
                    self.request_source[row["case_id"]] = name

        self.ads: dict[str, Row] = {a["ad_id"]: a for a in _rows(os.path.join(r, "ads.sqlite"), "ads")}
        self.scopes: dict[str, Row] = {
            s["scope_id"]: s for s in _rows(os.path.join(r, "case_scopes.sqlite"), "case_scopes")
        }
        self.deliveries: dict[str, Row] = {
            d["delivery_id"]: d for d in _rows(os.path.join(r, "delivery_report.sqlite"), "delivery_report")
        }
        self.outcomes = _rows(os.path.join(r, "outcome_reports.sqlite"), "outcome_reports")
        self.secondaries = _rows(os.path.join(r, "secondary_reports.sqlite"), "secondary_reports")
        self.limits = _rows(os.path.join(r, "ad_limits.sqlite"), "ad_limits")
        self.ab_rows = _rows(os.path.join(r, "ab_tests.sqlite"), "ab_tests")
        self.segments = _rows(os.path.join(r, "video_segment_metrics.sqlite"), "video_segment_metrics")

        self.scopes_by_case: dict[str, list[Row]] = defaultdict(list)
        for s in self.scopes.values():
            if s["case_id"]:
                self.scopes_by_case[s["case_id"]].append(s)
        self.deliveries_by_scope: dict[str, list[Row]] = defaultdict(list)
        for d in self.deliveries.values():
            self.deliveries_by_scope[d["scope_id"]].append(d)
        self.outcomes_by_delivery = self._group(self.outcomes, "delivery_id")
        self.secondaries_by_delivery = self._group(self.secondaries, "delivery_id")
        self.segments_by_delivery = self._group(self.segments, "delivery_id")
        self.limits_by_scope = self._group(self.limits, "scope_id")
        self.ab_by_comparison = self._group(self.ab_rows, "comparison_id")
        self.ab_by_delivery = self._group(self.ab_rows, "delivery_id")
        self.record_index = self._build_record_index()

    @staticmethod
    def _group(rows: list[Row], key: str) -> dict[str, list[Row]]:
        out: dict[str, list[Row]] = defaultdict(list)
        for row in rows:
            out[row[key]].append(row)
        return out

    def _build_record_index(self) -> dict[str, tuple[str, Row]]:
        idx: dict[str, tuple[str, Row]] = {}
        for kind, rows, key in (
            ("outcome_report", self.outcomes, "report_id"),
            ("secondary_report", self.secondaries, "report_id"),
            ("ad_limit", self.limits, "limit_id"),
            ("video_segment", self.segments, "segment_report_id"),
        ):
            for row in rows:
                idx[row[key]] = (kind, row)
        for d in self.deliveries.values():
            idx[d["delivery_id"]] = ("delivery", d)
        for s in self.scopes.values():
            idx[s["scope_id"]] = ("scope", s)
        for a in self.ads.values():
            idx[a["ad_id"]] = ("ad", a)
        for cid, rows in self.ab_by_comparison.items():
            idx[cid] = ("ab_test", {"comparison_id": cid, "arms": sorted({r["arm_id"] for r in rows})})
        for cid in self.requests:
            idx[cid] = ("request", self.requests[cid])
        return idx

    # ------------------------------------------------------------------ briefs
    @cached_property
    def briefs(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        folder = os.path.join(self.root, "campaign_briefs")
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".md"):
                continue
            text = open(os.path.join(folder, name), encoding="utf-8").read()
            m = re.search(r"campaign_\d+", text)
            if m:
                out[m.group(0)] = {"file": f"campaign_briefs/{name}", "text": text}
        return out

    def brief(self, campaign_id: str) -> dict[str, str] | None:
        return self.briefs.get(campaign_id)

    # ------------------------------------------------------------------ helpers
    def peer_ads(self, campaign_id: str) -> list[Row]:
        return [a for a in self.ads.values() if a["campaign_id"] == campaign_id and a["ad_source"] == "peer"]

    def campaign_ads(self, campaign_id: str) -> list[Row]:
        return [a for a in self.ads.values() if a["campaign_id"] == campaign_id and a["ad_source"] == "campaign"]

    def deliveries_for_ad(self, ad_id: str) -> list[Row]:
        return [d for d in self.deliveries.values() if d["ad_id"] == ad_id]

    def source_exists(self, source_id: str) -> bool:
        return source_id in self.record_index or source_id.startswith("campaign_briefs/") or source_id in self.briefs
