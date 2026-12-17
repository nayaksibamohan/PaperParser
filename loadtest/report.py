"""Turn one load-test run into a markdown section for docs/perf-baseline.md.

  python loadtest/report.py --stats loadtest/results/ramp_stats.csv --title "Ramp" \
      --start 1733800000 --end 1733801000 --prometheus http://localhost:9090

--stats is Locust's `--csv` output (<prefix>_stats.csv). If --prometheus,
--start and --end (unix seconds) are given, it also reports per-stage p95s and
saturation signals over exactly that window, so "what saturated first" is read
from data rather than guessed. Prometheus being unreachable is not fatal.
"""

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request

# (label, promql with $W window placeholder, how to read: max over the window)
SATURATION = [
    ("API CPU-bound proxy: in-flight requests (max)", "max_over_time(sum(paperparser_http_requests_in_flight)[$W:15s])"),
    ("anyio threadpool borrowed / total (max)",
     "max_over_time((max(paperparser_threadpool_borrowed_tokens) / max(paperparser_threadpool_total_tokens))[$W:15s])"),
    ("DB pool checked out / capacity (max)",
     "max_over_time((max(paperparser_db_pool_checked_out) / max(paperparser_db_pool_capacity))[$W:15s])"),
]
STAGES = "histogram_quantile(0.95, sum by (le, stage) (rate(paperparser_ingestion_stage_latency_seconds_bucket[$W])))"


def read_stats(path: str) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "name": r["Name"], "type": r.get("Type", ""),
                "requests": int(r["Request Count"]), "failures": int(r["Failure Count"]),
                "rps": float(r["Requests/s"]),
                "p50": r["50%"], "p95": r["95%"], "p99": r["99%"],
            })
    return rows


def table(rows: list[dict]) -> str:
    out = ["| Endpoint | Requests | Failures | RPS | p50 (ms) | p95 (ms) | p99 (ms) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        name = "**Aggregated**" if r["name"] == "Aggregated" else f"`{r['name']}`"
        out.append(f"| {name} | {r['requests']} | {r['failures']} | {r['rps']:.1f} | {r['p50']} | {r['p95']} | {r['p99']} |")
    return "\n".join(out)


def prom_query(base: str, query: str, at: float) -> list[dict]:
    url = f"{base}/api/v1/query?" + urllib.parse.urlencode({"query": query, "time": at})
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.load(resp)["data"]["result"]


def prometheus_section(base: str, start: float, end: float) -> str:
    window = f"{int(end - start)}s"
    lines = []
    try:
        for label, q in SATURATION:
            res = prom_query(base, q.replace("$W", window), end)
            lines.append(f"- {label}: {float(res[0]['value'][1]):.2f}" if res else f"- {label}: no data")
        stages = prom_query(base, STAGES.replace("$W", window), end)
        if stages:
            lines.append("- Ingestion stage p95 (s): " + ", ".join(
                f"{s['metric']['stage']}={float(s['value'][1]):.1f}" for s in sorted(stages, key=lambda s: -float(s["value"][1]))
                if s["value"][1] != "NaN"))
    except Exception as exc:  # noqa: BLE001 - the report must still be produced
        return f"_Prometheus section unavailable: {exc}_"
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--prometheus")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    args = ap.parse_args()

    rows = read_stats(args.stats)
    # Aggregated row last; drop endpoints with no traffic.
    rows = sorted([r for r in rows if r["requests"]], key=lambda r: r["name"] == "Aggregated")
    print(f"### {args.title}\n")
    print(table(rows))
    if args.prometheus and args.start and args.end:
        print("\nSaturation over the run:\n")
        print(prometheus_section(args.prometheus, args.start, args.end))
    print()


if __name__ == "__main__":
    sys.exit(main())
