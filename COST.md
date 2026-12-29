# Cost Report

Measured with `scripts/cost_report.py` on 20 sequential predictions per run, model `qwen2.5:3b`, same inputs in both runs.

- Before: 2026-12-27T16:27:56+00:00 (`TOOL_SCHEMA_MODE=full`)
- After: 2026-12-29T16:00:17+00:00 (`TOOL_SCHEMA_MODE=compact`)
- Machine: Linux x86_64

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Prompt tokens per request | 586.6 | 334.0 | -43.1% |
| Completion tokens per request | 153.4 | 20.0 | -87.0% |
| Mean latency (s) | 17.64 | 2.53 | -85.6% |
| P95 latency (s) | 19.43 | 2.84 | -85.4% |
| Successful predictions (%) | 75.0 | 100.0 | +33.3% |
| Cost per 1,000 successful predictions (USD) | 1.0874 | 0.1171 | -89.2% |

## How the cost is calculated

The project runs on our own laptop, so the cloud bill is $0. To give the compute a price, we charge the measured time at the rate of a comparable cloud machine: **$0.1664/hour** (AWS t3.xlarge, 4 vCPU and 16 GiB, on-demand Linux, us-east-1, checked December 2026).

`cost per 1,000 = seconds per successful prediction / 3600 x hourly rate x 1000`

One such machine left on all month costs about $121.47 (730 hours), however many requests it serves. The optimisation does not lower that bill by itself. It lets the same machine serve more predictions.

Limits: requests were sent one at a time, a laptop CPU is not identical to the cloud machine, and electricity is not included.

## The optimisation

The agent always sends the user's validated values to the Part 1 API and never uses numbers written by the LLM. In `full` mode the LLM still generated all ten values, and the agent threw them away. In `compact` mode the LLM only decides to call the tool, so it reads and generates fewer tokens.

Trade-off: we lose the check that the LLM's tool call contains the ten expected fields. The input itself is still validated before the call.
