#!/usr/bin/env bash
# Runs every baseline scenario in order and prints markdown sections for docs/perf-baseline.md.
#
#   export LOADTEST_EMAIL=... LOADTEST_PASSWORD=...     # an existing admin user
#   ./loadtest/run_baseline.sh            # everything (~50 min)
#   QUICK=1 ./loadtest/run_baseline.sh    # 2-minute smoke version of each scenario
#
# Requires: docker compose, python3 with `pip install -r loadtest/requirements.txt`.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${LOADTEST_EMAIL:?set LOADTEST_EMAIL}" "${LOADTEST_PASSWORD:?set LOADTEST_PASSWORD}"
API="${API_URL:-http://localhost:8000}"
PROM="${PROMETHEUS_URL:-http://localhost:9090}"
OUT=loadtest/results
COMPOSE=(docker compose -f docker-compose.yml -f docker-compose.loadtest.yml)
MAX_USERS="${LOADTEST_MAX_USERS:-100}"
SOAK="${LOADTEST_SOAK_SECONDS:-1800}"
[ "${QUICK:-0}" = 1 ] && SOAK=120
mkdir -p "$OUT"; export LOADTEST_EMAIL LOADTEST_PASSWORD LOADTEST_MAX_USERS="$MAX_USERS" LOADTEST_SOAK_SECONDS="$SOAK"

echo "== starting the stack with stubbed LLM/embeddings"
"${COMPOSE[@]}" up -d --build
until curl -fsS "$API/health" >/dev/null 2>&1; do sleep 3; done

echo "== seeding corpus"
GROUP_JSON=$("${COMPOSE[@]}" run --rm -T -e PYTHONPATH=/app -e LOADTEST_EMAIL -e LOADTEST_PASSWORD \
  -v "$PWD/loadtest:/loadtest" worker python /loadtest/seed_corpus.py --docs "${SEED_DOCS:-200}" | tee /dev/stderr | tail -1)
DOC_GROUP=$(sed -E 's/.*document group ([0-9a-f-]+).*/\1/' <<<"$GROUP_JSON")

# scenario name | shape | repeat ratio | duration for flat runs
scenario() {
  local name=$1 shape=$2 repeat=$3 run_time=$4
  local start end; start=$(date +%s)
  echo "== scenario: $name"
  LOADTEST_SHAPE=$shape LOADTEST_REPEAT_RATIO=$repeat python3 -m locust -f loadtest/locustfile.py --headless \
    --host "$API" --csv "$OUT/$name" --csv-full-history ${run_time:+-t "$run_time" -u "$MAX_USERS" -r 10} \
    >"$OUT/$name.log" 2>&1 || echo "locust exited non-zero for $name (see $OUT/$name.log)"
  end=$(date +%s)
  python3 loadtest/report.py --stats "$OUT/${name}_stats.csv" --title "$name" \
    --prometheus "$PROM" --start "$start" --end "$end" | tee "$OUT/$name.md"
}

if [ "${QUICK:-0}" = 1 ]; then T=2m; else T=10m; fi
scenario ramp        ramp  0.5 ""
scenario soak        soak  0.5 ""
scenario cache-hit   flat  0.95 "$T"
scenario cache-miss  flat  0.0  "$T"

echo "== ingestion burst"
python3 loadtest/ingestion_burst.py --api "$API" --group "$DOC_GROUP" --count "${BURST_COUNT:-50}" --out "$OUT/ingestion_burst.json"

echo; echo "Done. Paste $OUT/*.md and $OUT/ingestion_burst.json into docs/perf-baseline.md,"
echo "and fill in the hardware table. While it ran, Grafana (http://localhost:3000) recorded the same window."
