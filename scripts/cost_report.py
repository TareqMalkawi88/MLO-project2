"""Measure the agent's cost per prediction and write COST.md.

Uses only the standard library. Run from the repository root, with the
agent reachable on :8080 and its metrics on :9101 (see docs/DEPLOYMENT.md).

  python scripts/cost_report.py measure --out cost/before.json
  python scripts/cost_report.py measure --out cost/after.json
  python scripts/cost_report.py report
  python scripts/cost_report.py load --seconds 240
"""

import argparse
import csv
import json
import platform
import re
import statistics
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "observability" / "drift" / "reference.csv"
SUCCESS = "Experimental Breast Cancer Classification Result"


def get(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def predict(url, features):
    """Return (seconds, answer) for one prediction."""
    body = json.dumps({"message": json.dumps(features)}).encode("utf-8")
    request = urllib.request.Request(
        url + "/chat", data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        answer = json.load(response)["answer"]
    return time.perf_counter() - start, answer


def sample_rows(count):
    """Evenly spaced rows, so every run uses the same inputs."""
    with open(REFERENCE, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    picked = [rows[i * len(rows) // count] for i in range(count)]
    return [{k: float(v) for k, v in row.items() if k != "target"}
            for row in picked]


def token_totals(metrics_url):
    text = get(metrics_url + "/metrics")
    return {
        kind: sum(float(v) for v in re.findall(
            rf'^agent_tokens_total{{token_type="{kind}"}} (\S+)$', text, re.M))
        for kind in ("prompt", "completion")
    }


def measure(args):
    config = json.loads(get(args.url + "/healthz"))
    print(f"Model {config['model']}, mode {config['tool_schema_mode']}")
    rows = sample_rows(args.runs)

    print("Warming up (not measured)...")
    predict(args.url, rows[0])

    before = token_totals(args.metrics)
    latencies, succeeded = [], 0
    for number, row in enumerate(rows, 1):
        seconds, answer = predict(args.url, row)
        ok = answer.startswith(SUCCESS)
        succeeded += ok
        latencies.append(seconds)
        print(f"{number}/{args.runs}  {seconds:.2f}s  "
              f"{'ok' if ok else answer.splitlines()[0]}")
    after = token_totals(args.metrics)

    if not succeeded:
        raise SystemExit("No prediction succeeded. Nothing was saved.")

    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}",
        "model": config["model"],
        "tool_schema_mode": config["tool_schema_mode"],
        "requests": args.runs,
        "succeeded": succeeded,
        "prompt_tokens": (after["prompt"] - before["prompt"]) / args.runs,
        "completion_tokens":
            (after["completion"] - before["completion"]) / args.runs,
        "mean_seconds": statistics.mean(latencies),
        "p95_seconds": sorted(latencies)[max(0, -(-95 * args.runs // 100) - 1)],
        # Failed requests also use compute, so successes carry their cost.
        "seconds_per_success": sum(latencies) / succeeded,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}")


def report(args):
    b = json.loads(Path(args.before).read_text(encoding="utf-8"))
    a = json.loads(Path(args.after).read_text(encoding="utf-8"))
    if (b["tool_schema_mode"], a["tool_schema_mode"]) != ("full", "compact"):
        raise SystemExit("Expected before=full and after=compact. "
                         "Measure again in the right mode.")
    if (b["model"], b["requests"]) != (a["model"], a["requests"]):
        raise SystemExit("Both runs must use the same model and request count.")

    for run in (b, a):
        run["cost"] = run["seconds_per_success"] / 3600 * args.rate * 1000
        run["success"] = 100 * run["succeeded"] / run["requests"]

    def row(label, key, fmt):
        change = "n/a" if not b[key] else f"{(a[key] / b[key] - 1) * 100:+.1f}%"
        return f"| {label} | {b[key]:{fmt}} | {a[key]:{fmt}} | {change} |"

    text = "\n".join([
        "# Cost Report",
        "",
        f"Measured with `scripts/cost_report.py` on {b['requests']} sequential "
        f"predictions per run, model `{b['model']}`, same inputs in both runs.",
        "",
        f"- Before: {b['measured_at']} (`TOOL_SCHEMA_MODE=full`)",
        f"- After: {a['measured_at']} (`TOOL_SCHEMA_MODE=compact`)",
        f"- Machine: {a['machine']}",
        "",
        "| Metric | Before | After | Change |",
        "|---|---:|---:|---:|",
        row("Prompt tokens per request", "prompt_tokens", ".1f"),
        row("Completion tokens per request", "completion_tokens", ".1f"),
        row("Mean latency (s)", "mean_seconds", ".2f"),
        row("P95 latency (s)", "p95_seconds", ".2f"),
        row("Successful predictions (%)", "success", ".1f"),
        row("Cost per 1,000 successful predictions (USD)", "cost", ".4f"),
        "",
        "## How the cost is calculated",
        "",
        "The project runs on our own laptop, so the cloud bill is $0. To give "
        "the compute a price, we charge the measured time at the rate of a "
        f"comparable cloud machine: **${args.rate}/hour** ({args.rate_source}).",
        "",
        "`cost per 1,000 = seconds per successful prediction / 3600 x hourly "
        "rate x 1000`",
        "",
        f"One such machine left on all month costs about "
        f"${args.rate * 730:.2f} (730 hours), however many requests it serves. "
        "The optimisation does not lower that bill by itself. It lets the same "
        "machine serve more predictions.",
        "",
        "Limits: requests were sent one at a time, a laptop CPU is not "
        "identical to the cloud machine, and electricity is not included.",
        "",
        "## The optimisation",
        "",
        "The agent always sends the user's validated values to the Part 1 API "
        "and never uses numbers written by the LLM. In `full` mode the LLM "
        "still generated all ten values, and the agent threw them away. In "
        "`compact` mode the LLM only decides to call the tool, so it reads and "
        "generates fewer tokens.",
        "",
        "Trade-off: we lose the check that the LLM's tool call contains the ten "
        "expected fields. The input itself is still validated before the call.",
        "",
    ])
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"Saved {args.out}")


def load(args):
    rows = sample_rows(50)
    end = time.monotonic() + args.seconds
    number = 0
    while time.monotonic() < end:
        seconds, answer = predict(args.url, rows[number % len(rows)])
        number += 1
        status = "ok" if answer.startswith(SUCCESS) else answer.splitlines()[0]
        print(f"{time.strftime('%H:%M:%S')}  {seconds:.2f}s  {status}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("measure", help="measure one configuration")
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--metrics", default="http://127.0.0.1:9101")
    p.set_defaults(run=measure)

    p = commands.add_parser("report", help="write COST.md from two measurements")
    p.add_argument("--before", default="cost/before.json")
    p.add_argument("--after", default="cost/after.json")
    p.add_argument("--out", default="COST.md")
    p.add_argument("--rate", type=float, default=0.1664)
    p.add_argument("--rate-source", default="AWS t3.xlarge, 4 vCPU and 16 GiB, "
                   "on-demand Linux, us-east-1, checked December 2026")
    p.set_defaults(run=report)

    p = commands.add_parser("load", help="send predictions for the fault demo")
    p.add_argument("--seconds", type=int, default=240)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.set_defaults(run=load)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
