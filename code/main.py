"""Run the campaign-planning agent over a request file and write output.csv.

Examples (from the repository root):
  python3 code/main.py                       # 500 scored requests -> ./output.csv
  python3 code/main.py --split sample        # 37 sample requests -> code/runs/sample/output.csv
  python3 code/main.py --cases case_01,case_02 --split sample
  python3 code/main.py --baseline-only       # no LLM: deterministic baseline (for comparison)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.agent import CampaignAgent  # noqa: E402
from agent.config import CODE_DIR, REPO_DIR, load_settings  # noqa: E402
from agent.creative import CreativeInspector  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.validate import OUTPUT_COLUMNS, to_csv_row  # noqa: E402

SPLITS = {"scored": "marketing_requests.csv", "sample": "sample_marketing_requests.csv"}


def write_csv(path: str, rows: list[dict[str, str]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=sorted(SPLITS), default="scored")
    ap.add_argument("--cases", help="comma-separated case ids (subset of the split)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", help="output CSV path")
    ap.add_argument("--run-label", help="folder name under code/runs and code/traces")
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()

    settings = load_settings()
    ds = Dataset(settings.dataset_dir)
    case_ids = [c for c, src in ds.request_source.items() if src == SPLITS[args.split]]
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        case_ids = [c for c in wanted if c in ds.requests]
    if args.limit:
        case_ids = case_ids[: args.limit]

    label = args.run_label or args.split
    run_dir = os.path.join(CODE_DIR, "runs", label)
    traces_dir = os.path.join(settings.traces_dir, label)
    os.makedirs(run_dir, exist_ok=True)
    out_path = args.out or (os.path.join(REPO_DIR, "output.csv") if args.split == "scored" and not args.cases and not args.limit
                            else os.path.join(run_dir, "output.csv"))

    if args.baseline_only:
        from agent.agent import CampaignAgent as _A
        agent = _A.__new__(_A)
        agent.ds = ds
        rows = [to_csv_row(agent._fallback(c, {})) for c in case_ids]
        write_csv(out_path, rows)
        print(f"baseline: wrote {len(rows)} rows to {out_path}")
        return

    from agent.llm import LLMClient
    usage_path = os.path.join(run_dir, "usage.jsonl")
    llm = LLMClient(settings, usage_path)
    inspector = CreativeInspector(ds, llm, settings.vision_model, settings.cache_dir)

    # Describe every client/peer asset once (cached on disk) before planning.
    media = sorted({p for a in ds.ads.values() for p in CreativeInspector.assets(a["media_path"])})
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers or settings.workers) as pool:
        for f in as_completed([pool.submit(inspector.describe_media, m) for m in media]):
            f.result()
    print(f"media catalog ready: {len(media)} assets ({time.time() - t0:.0f}s)")

    agent = CampaignAgent(ds, llm, settings.planner_model, inspector, traces_dir)
    results: dict[str, dict] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers or settings.workers) as pool:
        futs = {pool.submit(agent.run, c): c for c in case_ids}
        for i, f in enumerate(as_completed(futs), 1):
            cid = futs[f]
            results[cid] = f.result()
            if i % 10 == 0 or i == len(case_ids):
                print(f"[{i}/{len(case_ids)}] {time.time() - t0:.0f}s", flush=True)

    rows = [to_csv_row(results[c]) for c in case_ids]
    write_csv(out_path, rows)
    meta = {"split": args.split, "cases": len(case_ids), "planner_model": settings.planner_model,
            "vision_model": settings.vision_model, "provider": settings.provider, "output": out_path,
            "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)
    print(f"wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
