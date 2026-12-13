# Campaign allocation agent

An LLM agent that decides which ads to fund, where to run them and how much to spend, and cites the records behind every decision. Built for **HackerRank Orchestrate (December 2026): "Are the Campaigns Working?"**, a 24-hour AI agent hackathon.

## The problem

An agency runs 30 client campaigns and has 500 budget requests to answer. Each client wants to improve one result, such as cheaper fulfilled orders, while keeping a second metric within a limit, such as returns at or below 8%. For each request the agent must:

- use only evidence reported before the request's `as_of` cutoff;
- stay within the budget, each scope's spending cap and each ad's spending limit;
- check creative requirements, such as "max 4-second video slot", against the creative that actually ran;
- interpret finished A/B tests, or propose a new one with its cost and timing;
- leave money unallocated when the evidence doesn't support spending it.

The output is one structured plan per request in `output.csv`: allocations, metrics, evidence citations, comparisons and a short rationale.

## Approach

The model reads and judges; code computes and enforces.

```mermaid
flowchart TD
    R["Client request + as_of cutoff"] --> E["Evidence engine<br/>cutoff filtering, controlling reports, limits"]
    E --> D["Dossier<br/>candidates, blockers, comparisons, baseline"]
    D --> P["Planner: Claude Haiku 5.5 tool-use loop"]
    P <--> T["Tools<br/>allocate, vision checks, evidence lookups,<br/>schedule_test, calculate"]
    P -- "submit_plan" --> V["Validator"]
    V -- "errors, warnings" --> P
    V --> O["One row in output.csv"]
```

- **Evidence engine** (`code/agent/evidence.py`): applies the cutoff to every record, picks the controlling outcome report, checks the secondary metric and the active ad limit, and pools spend, cost per outcome and net value.
- **Planner** (`code/agent/agent.py`): a Claude Haiku 5.5 tool-use loop. It reads rules the tables don't hold, such as shared caps, booking blocks, outcome floors and test prices, and passes them to an exact greedy allocator. It never does the allocation arithmetic itself.
- **Vision checks** (`code/agent/creative.py`): judge creative requirements on the video frames that actually played in that placement, or on carousel cards or stills. Two independent readings, and a third when they disagree.
- **Validator** (`code/agent/validate.py`): rejects any plan that funds an ineligible scope, a pending or failing metric, more than a cap or limit allows, an unchecked creative, or an unknown record. The model gets the errors back and revises. If it can't, the agent falls back to a deterministic baseline.
- **Evaluator** (`code/evaluation/main.py`): recomputes every decision from the raw SQLite tables with its own queries, then an LLM judge scores evidence, reasoning and decision.

Design details: [`code/README.md`](code/README.md).

## Results (500 scored requests)

| Measure | Result |
| --- | --- |
| Plans accepted by the validator | 500 of 500, no fallbacks |
| Evaluator verdicts | 441 PASS, 59 WARN, 0 FAIL |
| Judge scores (1 to 5) | Evidence 4.73, reasoning 4.21, decision 4.91 |
| 37 worked examples | Allocations matched 37 of 37; comparison statuses 36 of 37 (measured before the last validator fixes) |
| Requests whose creative must match a label | Expected creative picked in 19 of 20 |
| Cost | $1.59 for the agent run (1,580 model calls, about $0.003 per request), plus $0.39 for the judge |

- Per-case verdicts: [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md)
- Tokens and cost: [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md)
- Example agent traces in [`examples/traces/`](examples/traces/): case_54 (a straight allocation), case_71 (creative requirement checks), case_50 (a proposed test with its schedule and cost), case_642 (a known miss)

## Known limitations

- **case_642:** the request settles a pending secondary metric with a worst-case bound (at most 2.0% against a 2% limit). The validator rejects every pending secondary, so the agent funded a costlier ad with a confirmed rate.
- **case_171:** a borderline creative label. The vision check accepted the matching ad in testing but rejected it in this run, so the budget stayed unallocated.
- **Judge independence:** the judge's case digest is built with the agent's own evidence engine, and the judge is the same model as the planner, so the two can share blind spots. The evaluator's deterministic checks are the independent gate.
- **Run-to-run variation:** wording, optional comparisons and, occasionally, how a request rule is read can change between runs. The validator keeps every run within the hard rules.

## Run it

Requirements: Python 3.10+, `ffmpeg` and `ffprobe` on `PATH` for video frames, and an Anthropic or OpenRouter API key.

The challenge data is not included here. From the root of this repository, copy it from the official starter repo:

```bash
git clone https://github.com/interviewstreet/hackerrank-orchestrate-december26.git ../hackerrank-orchestrate-december26
cp -R ../hackerrank-orchestrate-december26/dataset ./dataset
```

Set up the environment and add one API key to `.env`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
cp code/.env.example .env
```

Run:

```bash
.venv/bin/python code/main.py --split sample --baseline-only   # deterministic baseline, no API calls
.venv/bin/python code/main.py --split sample                   # 37 worked examples -> code/runs/sample/output.csv
.venv/bin/python code/main.py                                  # 500 scored requests -> ./output.csv
.venv/bin/python code/evaluation/main.py --split scored        # evaluator -> code/evaluation/evaluation.md
```

A full scored run costs a few dollars of API usage. The first run also describes the media assets once and caches the result.

## Layout

```
code/
  main.py          entry point
  agent/           evidence engine, dossier, planner, tools, vision checks, validator
  evaluation/      evaluator, usage report, and the submitted run's reports
examples/traces/   four agent traces from the scored run
dataset/           challenge data (not committed; see "Run it")
```

## Notes

- The campaign data, briefs and creatives come from HackerRank's challenge repository and are not redistributed here. The challenge describes its performance figures as synthetic.
- Built during the hackathon with Claude Code as the AI coding assistant.
