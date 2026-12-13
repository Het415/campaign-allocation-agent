# Token usage and cost (scored run)

Run that produced the submitted `output.csv`: **500 requests**, provider **openrouter** (OpenRouter, Anthropic-compatible endpoint).
Models: claude-haiku-5-5. Prices used (USD per million tokens, input / output / cache read / cache write): claude-haiku-5-5 0.1 / 0.5 / 0.01 / 0.125.
Token counts come from the `usage` field of every API response, logged per call to `runs/<run>/usage.jsonl`.

## Agent run (planner + vision)

- Model calls: **1580**
- Input tokens: **21,788,280** (uncached 4,230; cache writes 4,521,600; cache reads 17,262,450)
- Output tokens (incl. thinking): **1,705,523**
- Total tokens: **23,493,803**; average per request: **46,988**
- Estimated cost: **$1.5910**; per request: **$0.00318**; billed by the provider: **$1.5910** (1580 calls reported a cost)

### By model

| Group | Calls | Input (uncached) | Cache write | Cache read | Output | Total tokens | Est. cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 1580 | 4,230 | 4,521,600 | 17,262,450 | 1,705,523 | 23,493,803 | 1.5910 |

### By purpose

| Group | Calls | Input (uncached) | Cache write | Cache read | Output | Total tokens | Est. cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 / planner | 1545 | 4,090 | 4,441,029 | 17,180,220 | 1,672,496 | 23,297,835 | 1.5636 |
| claude-haiku-5-5 / vision:check_requirement | 35 | 140 | 80,571 | 82,230 | 33,027 | 195,968 | 0.0274 |

## Evaluator (LLM judge over the same run)

- Model calls: **500**; total tokens **1,960,905**; estimated cost **$0.3878** ($0.00078 per request)

| Group | Calls | Input (uncached) | Cache write | Cache read | Output | Total tokens | Est. cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 500 | 1,481,553 | 0 | 0 | 479,352 | 1,960,905 | 0.3878 |

## Overall (agent + evaluator)

- Model calls: **2080**
- Total tokens: **25,454,708** (average 50,909 per request)
- Estimated cost: **$1.9788** ($0.00396 per request)

## One-time cache builds reused by this run

Vision results are cached under `cache/` (media descriptions; creative-requirement checks keyed by ad, requirement text, played window, model and prompt version). These calls were made before the run above, which reused their results; a cold run makes the checks it needs itself. The table is an upper bound: some of these checks were for requirement phrasings the run did not reuse.

| Cache | Calls | Total tokens | Est. cost (USD) | Billed (USD) |
| --- | --- | --- | --- | --- |
| Media descriptions (88 assets) | 92 | 625,935 | 0.1728 | 0.1728 |
| Creative checks: QA re-check of pilot and dry-run checks | 208 | 1,197,004 | 0.1742 | 0.1742 |
| Creative checks: label-case test, final prompt | 79 | 396,357 | 0.0560 | 0.0560 |
| Creative checks: earlier full run (scored_v1) | 57 | 296,618 | 0.0427 | 0.0427 |
| Creative checks: earlier full run (scored_v2) | 16 | 111,889 | 0.0135 | 0.0135 |

- Cold-run agent cost, upper bound (run + cache builds): **$2.0502** ($0.00410 per request)

