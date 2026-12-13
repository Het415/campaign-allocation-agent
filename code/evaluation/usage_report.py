"""Build evaluation/usage_report.md from the JSONL usage logs of a run.

  python3 code/evaluation/usage_report.py --run scored
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

from agent.config import PRICES  # noqa: E402
from agent.llm import cost_of  # noqa: E402


def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def table(recs: list[dict], key) -> list[str]:
    g = defaultdict(lambda: defaultdict(float))
    for r in recs:
        k = key(r)
        g[k]["calls"] += 1
        for f in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            g[k][f] += r.get(f, 0)
        g[k]["cost"] += cost_of(r)
    lines = ["| Group | Calls | Input (uncached) | Cache write | Cache read | Output | Total tokens | Est. cost (USD) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in sorted(g):
        v = g[k]
        tot = v["input_tokens"] + v["output_tokens"] + v["cache_read_input_tokens"] + v["cache_creation_input_tokens"]
        lines.append(f"| {k} | {int(v['calls'])} | {int(v['input_tokens']):,} | {int(v['cache_creation_input_tokens']):,} | "
                     f"{int(v['cache_read_input_tokens']):,} | {int(v['output_tokens']):,} | {int(tot):,} | {v['cost']:.4f} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scored")
    ap.add_argument("--out", default=os.path.join(HERE, "usage_report.md"))
    ap.add_argument("--cache-log", action="append", default=[],
                    help="LABEL=PATH[@UNIX_TS][#PURPOSE_PREFIX]: a usage log of calls that built caches this run reused")
    args = ap.parse_args()
    run_dir = os.path.join(CODE, "runs", args.run)
    meta = json.load(open(os.path.join(run_dir, "run_meta.json"))) if os.path.exists(os.path.join(run_dir, "run_meta.json")) else {}
    agent = load(os.path.join(run_dir, "usage.jsonl"))
    judge = load(os.path.join(run_dir, "judge_usage.jsonl"))
    n = meta.get("cases") or len({r["case_id"] for r in agent if r.get("case_id")}) or 1

    def totals(recs: list[dict]) -> dict:
        t = defaultdict(float)
        for r in recs:
            t["calls"] += 1
            for f in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                t[f] += r.get(f, 0)
            t["cost"] += cost_of(r)
            t["billed"] += r.get("billed_cost_usd") or 0.0
            t["billed_calls"] += 1 if r.get("billed_cost_usd") is not None else 0
        t["all_input"] = t["input_tokens"] + t["cache_read_input_tokens"] + t["cache_creation_input_tokens"]
        t["total"] = t["all_input"] + t["output_tokens"]
        return t

    ta, tj = totals(agent), totals(judge)
    models = sorted({r["model"] for r in agent + judge})
    provider = meta.get("provider") or (agent[0]["provider"] if agent else "unknown")
    lines = [
        f"# Token usage and cost ({args.run} run)", "",
        f"Run that produced the submitted `output.csv`: **{n} requests**, provider **{provider}** "
        f"({'OpenRouter, Anthropic-compatible endpoint' if provider == 'openrouter' else 'Anthropic API'}).",
        f"Models: {', '.join(models)}. Prices used (USD per million tokens, input / output / cache read / cache write): "
        + "; ".join(f"{m} {PRICES[m][0]} / {PRICES[m][1]} / {PRICES[m][2]} / {PRICES[m][3]}" for m in models if m in PRICES) + ".",
        "Token counts come from the `usage` field of every API response, logged per call to `runs/<run>/usage.jsonl`.", "",
        "## Agent run (planner + vision)", "",
        f"- Model calls: **{int(ta['calls'])}**",
        f"- Input tokens: **{int(ta['all_input']):,}** (uncached {int(ta['input_tokens']):,}; cache writes {int(ta['cache_creation_input_tokens']):,}; cache reads {int(ta['cache_read_input_tokens']):,})",
        f"- Output tokens (incl. thinking): **{int(ta['output_tokens']):,}**",
        f"- Total tokens: **{int(ta['total']):,}**; average per request: **{ta['total'] / n:,.0f}**",
        f"- Estimated cost: **${ta['cost']:.4f}**; per request: **${ta['cost'] / n:.5f}**"
        + (f"; billed by the provider: **${ta['billed']:.4f}** ({int(ta['billed_calls'])} calls reported a cost)" if ta["billed_calls"] else ""), "",
        "### By model", "", *table(agent, lambda r: r["model"]), "",
        "### By purpose", "", *table(agent, lambda r: f"{r['model']} / {r['purpose']}"), "",
    ]
    if judge:
        lines += [
            "## Evaluator (LLM judge over the same run)", "",
            f"- Model calls: **{int(tj['calls'])}**; total tokens **{int(tj['total']):,}**; estimated cost **${tj['cost']:.4f}** "
            f"(${tj['cost'] / n:.5f} per request)", "", *table(judge, lambda r: r["model"]), "",
            "## Overall (agent + evaluator)", "",
            f"- Model calls: **{int(ta['calls'] + tj['calls'])}**",
            f"- Total tokens: **{int(ta['total'] + tj['total']):,}** (average {((ta['total'] + tj['total']) / n):,.0f} per request)",
            f"- Estimated cost: **${ta['cost'] + tj['cost']:.4f}** (${(ta['cost'] + tj['cost']) / n:.5f} per request)", "",
        ]
    caches = []
    for spec in args.cache_log:
        label, _, rest = spec.partition("=")
        rest, _, purpose = rest.partition("#")
        path, _, since = rest.partition("@")
        recs = [r for r in load(path if os.path.isabs(path) else os.path.join(CODE, path))
                if (not since or float(r.get("ts", 0)) >= float(since))
                and (not purpose or str(r.get("purpose", "")).startswith(purpose))]
        if recs:
            caches.append((label, totals(recs)))
    if caches:
        lines += ["## One-time cache builds reused by this run", "",
                  "Vision results are cached under `cache/` (media descriptions; creative-requirement checks keyed by ad, requirement "
                  "text, played window, model and prompt version). These calls were made before the run above, which reused their results; "
                  "a cold run makes the checks it needs itself. The table is an upper bound: some of these checks were for requirement "
                  "phrasings the run did not reuse.", "",
                  "| Cache | Calls | Total tokens | Est. cost (USD) | Billed (USD) |", "| --- | --- | --- | --- | --- |"]
        for label, t in caches:
            lines.append(f"| {label} | {int(t['calls'])} | {int(t['total']):,} | {t['cost']:.4f} | {t['billed']:.4f} |")
        cold = ta["cost"] + sum(t["cost"] for _, t in caches)
        lines += ["", f"- Cold-run agent cost, upper bound (run + cache builds): **${cold:.4f}** (${cold / n:.5f} per request)", ""]
    else:
        lines += ["Media descriptions and creative-requirement checks are cached under `cache/`; a rerun with a warm cache skips those "
                  "vision calls, so a cold run costs slightly more than a warm one."]
    open(args.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"wrote {args.out}: agent ${ta['cost']:.4f}, judge ${tj['cost']:.4f}")


if __name__ == "__main__":
    main()
