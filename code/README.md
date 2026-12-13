# Campaign allocation agent: HackerRank Orchestrate, December 2026

For each client request, the agent decides which ads to fund, in which scopes, and how much. It can also recommend creative edits and propose or interpret A/B tests. Money that the evidence does not support stays unallocated. The evaluator reviews each decision against the raw records.

## Setup

Requirements: Python 3.10+ (developed on 3.12), `ffmpeg`/`ffprobe` on `PATH` for reading frames from video ads, and an LLM key.

The code expects the challenge's `dataset/` folder beside `code/`. The top-level README explains how to get it; you can also point `DATASET_DIR` at it.

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
cp code/.env.example .env
```

Fill in one key in `.env`, which is read from the repository root or from `code/`:
- `OPENROUTER_API_KEY`: OpenRouter's Anthropic-compatible endpoint. This was used for the submitted run.
- `ANTHROPIC_API_KEY`: the Anthropic API directly. It takes precedence if both are set.

All model roles default to `claude-haiku-5-5`. You can override them with `PLANNER_MODEL`, `VISION_MODEL` and `JUDGE_MODEL`.

## Reproduce `output.csv` (one command)

```bash
.venv/bin/python code/main.py
```

This runs all 500 scored requests in `dataset/marketing_requests.csv` and writes:
- `./output.csv` at the repository root;
- one trace per case in `code/traces/scored/<case_id>.json`;
- a log of every model call in `code/runs/scored/usage.jsonl`.

Other entry points:

```bash
.venv/bin/python code/main.py --split sample                 # the 37 worked examples -> code/runs/sample/output.csv
.venv/bin/python code/main.py --baseline-only                 # deterministic baseline only, no model calls
.venv/bin/python code/evaluation/main.py --split scored       # evaluator -> code/evaluation/evaluation.md
.venv/bin/python code/evaluation/usage_report.py --run scored # tokens and cost -> code/evaluation/usage_report.md
```

## How it works

```
request ─► dossier (deterministic evidence) ─► Claude tool-use planner ─► validator ─► output row
                 ▲                                  │   ▲                    │
                 └──── evidence / allocator / vision tools ◄─┘   errors & warnings ┘
```

1. **Evidence engine** (`agent/evidence.py`, `agent/data.py`). Loads the SQLite tables and briefs, and applies the cutoff (`reported_on <= as_of`) to every record. For each eligible ad × scope it finds:
   - **the controlling outcome:** the latest visible report of the request's success event. Dashboard, operational or placeholder definitions don't qualify, and a null count with a settlement date means pending.
   - **the secondary metric:** the latest visible report, checked against the limit inclusively. A pending numerator or a zero denominator is not confirmed.
   - **the active ad limit:** the latest one effective and reported by the cutoff. Superseded and future limits are kept as context.
   - **pooled spend, CPO and net value** across repeated deliveries.

2. **Dossier** (`agent/context.py`). Gives the model a compact view of the case:
   - the request and the campaign brief;
   - scopes, with eligibility and caps;
   - every candidate's metrics and blockers;
   - ad limits, flagging those whose reason imposes a creative requirement;
   - delivery funnels, reports that don't qualify or arrived after the cutoff, and video segment windows;
   - completed A/B comparisons, analyzed per arm;
   - creatives and peer ads;
   - a deterministic baseline allocation.

3. **Planner** (`agent/agent.py`, `agent/tools.py`, `agent/prompts.py`). A Claude Haiku 5.5 tool-use loop reads the request wording, which often adds rules the tables don't hold: shared caps, fixed booking blocks, signed contribution terms, minimum-outcome floors, test prices and dates. Its tools:
   - `allocate`: the exact greedy allocator. It ranks by the objective (cost per outcome, outcomes per dollar or net value) and fills up to the tightest of budget, scope cap, ad limit and shared caps. Request rules go in as parameters, so the LLM never does allocation arithmetic itself.
   - `check_creative_requirement` and `inspect_creative`: vision checks on the frames that actually played in that placement (taken from the video segment report), on carousel cards, or on the still, together with the copy and CTA.
   - `get_delivery_records`, `analyze_comparison`, `schedule_test` (exact result dates, inventory and test cost), `calculate`, and `submit_plan`.

4. **Validator** (`agent/validate.py`). Rejects a plan that funds any of the following:
   - an ineligible scope or a pair with no evidence;
   - a pending primary or a failing or unsettled secondary;
   - a placement over its scope cap, ad limit or the budget;
   - an ad whose creative requirement is unchecked or failed;
   - anything citing an unknown record id.

   It also sends soft warnings once, for example about refs published after the cutoff, missing test-cost fields, a requested test that is missing, or a rationale whose unallocated figure disagrees with the plan. It then builds the output row: compact JSON, metrics filled from the records, and core evidence refs added for every funded placement. If the planner fails, the agent falls back to the deterministic baseline and drops any placement whose creative requirement can't be verified. The trace marks every fallback.

### How comparison results are used

- **Completed A/B tests** that are visible by the cutoff are analyzed per arm: spend, qualifying outcomes, cost per outcome, the pooled secondary counts and rate, and which arms meet the limit. The analysis also lists what actually differed between the arms: copy, CTA, media, played window and scope.
  - If more than one element differed, the result is credited to the whole ad, not to one element.
  - A test only changes today's funding through the evidence it adds for an eligible placement. An arm that is pending, or whose secondary fails, cannot justify spend.
- **Proposed tests** change one element. They list the arms, what is varied and what is held fixed, plus a decision rule on the primary and secondary results. Cost, budget fit and deadline fit come from `schedule_test`, using the request's signed prices and dates. A proposed test never reduces `unallocated_budget_usd`.

### Creative requirements

About 200 ad limits carry slot requirements, such as "max 4-second video slot", "white SKU still", or "green-sweater shot with the laptop out of frame". In about 126 scored cases these limits are active. In about 20 more, the request text itself requires the shipped creative to match a label, for example "football-season first-app-session explainer". The vision check:
- judges only conditions that the delivered ad can show;
- treats the asset file name as the creative's catalog name;
- reads a label as describing the whole ad: the asset carries the theme and the copy carries the message;
- sees the other ads offered to the same client as text-only contrast, so that a label picks out the creative it was written for rather than every ad on the same topic;
- takes two independent readings, plus a third when they disagree.

On the 20 label cases, the check picked the expected creative in 19 of 20 in testing and in the submitted run.

Results are cached on disk under `code/cache/checks/`, so a check is paid for once.

## How the evaluator reviews decisions (`evaluation/main.py`)

For each case the evaluator's deterministic checks recompute everything from the raw SQLite tables with their own queries, not the agent's code:
- **Decision:** budget and reconciliation, scope ownership and eligibility, confirmed outcomes, secondary compliance, ad-limit and scope-cap compliance, and room left unfunded.
- **Reasoning:** every reported CPO, rate and limit check; the comparison ids and arms; test-cost consistency; whether a requested test or a completed comparison is missing.
- **Evidence:** unknown record ids, refs published after the cutoff, funded scopes left uncited, and whether creative requirements were checked (from the trace).

An LLM judge (Claude Haiku 5.5) then scores evidence, reasoning and decision from 1 to 5, using a digest of the case. The digest is built with the agent's own evidence engine (`agent.evidence.build_candidates`), and the judge is the same model as the planner, so the judge is not fully independent of the agent; the deterministic checks are the independent gate. Verdicts:
- **FAIL:** any hard issue.
- **WARN:** a soft note, a flag from the judge, or a score of 2 or lower.
- **PASS:** otherwise.

For the sample split, the evaluator also reports agreement with the worked plans. The results are in `evaluation/evaluation.md` (one verdict per scored case, with the reason and the agent's steps) and in `evaluation/eval_results_scored.json`.

## Results of the submitted run

- **Scored split (500 requests):**
  - all 500 plans were accepted by the validator, with no fallbacks;
  - evaluator verdicts: PASS 441, WARN 59, FAIL 0;
  - judge means: evidence 4.73, reasoning 4.21, decision 4.91;
  - agent cost $1.59 (billed), about $0.0032 per request, plus $0.39 for the judge. See `evaluation/usage_report.md`.
- **Known misses, both flagged as WARN in `evaluation/evaluation.md`:**
  - **case_642:** the request settles a pending secondary metric with a worst-case bound (2 unresolved of 100, so at most 2.0%, which meets "at or below 2%"). The validator conservatively rejects every pending secondary, so the agent funded the costlier ad that had a confirmed rate. Only two scored requests use this worst-case template; the other, case_643, correctly fails at 3%.
  - **case_171:** a borderline creative label. "Weekend retailer availability multipack video" is carried by ad_68's copy, but ad_68 shares a festive-themed video with another ad. The vision check rejected it in this run, so the budget stayed unallocated. It accepted ad_68 in testing.
- **On the 20 requests whose creative must match a label, the vision check picked the expected creative in 19.**
- **Sample split (37 worked examples; measured before the last validator fixes):**
  - allocations, funded pairs and unallocated amounts match exactly in 37 of 37;
  - comparison statuses match in 36 of 37.

## Cost and reproducibility

- **Cost.** Haiku 5.5 is priced at $0.10 per million input tokens and $0.50 per million output tokens. The submitted run's model calls, tokens and cost are in `evaluation/usage_report.md`; OpenRouter reports the billed cost of each call, which is logged.
  - A full run costs a few dollars, including vision checks and the judge.
  - The first run also describes the 88 media assets once (about $0.17), and that result is cached.
- **Nondeterminism.** The deterministic parts give identical results on every run: evidence selection, eligibility, caps, the allocator arithmetic and the validator. LLM outputs can vary between runs. This affects:
  - wording;
  - which optional comparisons or creative notes are included;
  - occasionally, how a request rule is read.

  The validator limits how far that variation can go: a plan that breaks a hard rule is never written. A rerun can still differ slightly in wording, and in the few allocations that depend on interpreting the request text.
- **Caches.** `code/cache/` (media descriptions, extracted frames, creative checks) is not shipped and is rebuilt on the first run.

## Layout

```
code/
  main.py                 entry point (writes output.csv, traces, usage log)
  agent/                  data, evidence, planner (allocator), context (dossier), creative (vision),
                          tools, prompts, validate (checks + output assembly), agent (loop), llm, config
  evaluation/             main.py (evaluator), usage_report.py, evaluation.md, usage_report.md
  traces/<split>/         one JSON trace per case, written by a run (not committed; see ../examples/traces/)
  runs/<split>/           usage.jsonl (agent calls), judge_usage.jsonl, run_meta.json, written by a run (not committed)
  requirements.txt, .env.example
```
