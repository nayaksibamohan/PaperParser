#!/usr/bin/env bash
# Re-runs the same load against 1, 2 and 4 API replicas (override with
# REPLICAS_LIST="1 3") and writes loadtest/results/scale-<N>.md for each, so the
# effect of scaling out is a measured before/after instead of a claim.
#
#   export LOADTEST_EMAIL=... LOADTEST_PASSWORD=...     # an existing admin user
#   ./loadtest/run_scaling_comparison.sh                # ramp scenario per replica count (~12 min each)
#   QUICK=1 ./loadtest/run_scaling_comparison.sh        # 2-minute flat run per replica count
#
# Uses the same stubbed-LLM overlay as run_baseline.sh, so what changes between
# runs is only how many API containers share the load. Each replica loads the
# reranker and SPLADE models - make sure Docker has the RAM for the largest N.
#
# What to compare in the output (see docs/runbooks/scaling-out.md):
#   * peak RPS before p95 leaves the SLO  - should rise with N until a shared
#     dependency (Postgres, Qdrant, one CPU) saturates instead
#   * cache hit rate                      - should NOT fall as N grows (that is
#     what the shared Redis cache is for)
#   * threadpool / DB-pool saturation per replica
set -euo pipefail
cd "$(dirname "$0")/.."

: "${LOADTEST_EMAIL:?set LOADTEST_EMAIL}" "${LOADTEST_PASSWORD:?set LOADTEST_PASSWORD}"
API="${API_URL:-http://localhost:8000}"
PROM="${PROMETHEUS_URL:-http://localhost:9090}"
OUT=loadtest/results
COMPOSE=(docker compose -f docker-compose.yml -f docker-compose.loadtest.yml)
MAX_USERS="${LOADTEST_MAX_USERS:-100}"
REPLICAS_LIST="${REPLICAS_LIST:-1 2 4}"
mkdir -p "$OUT"
export LOADTEST_EMAIL LOADTEST_PASSWORD LOADTEST_MAX_USERS="$MAX_USERS"

seeded=0
for n in $REPLICAS_LIST; do
  echo "== API_REPLICAS=$n"
  API_REPLICAS=$n "${COMPOSE[@]}" up -d --build --remove-orphans

  # Ready = the gateway answers /readyz successfully several times in a row,
  # which (round-robin) means every replica has finished loading its models.
  ok=0
  until [ "$ok" -ge $((n * 3)) ]; do
    if curl -fsS "$API/readyz" >/dev/null 2>&1; then ok=$((ok + 1)); else ok=0; sleep 3; fi
  done

  if [ "$seeded" = 0 ]; then
    echo "== seeding corpus (once; it lives in Postgres/Qdrant, not in the replicas)"
    "${COMPOSE[@]}" run --rm -T -e PYTHONPATH=/app -e LOADTEST_EMAIL -e LOADTEST_PASSWORD \
      -v "$PWD/loadtest:/loadtest" worker python /loadtest/seed_corpus.py --docs "${SEED_DOCS:-200}" >&2
    seeded=1
  fi

  name="scale-$n"
  start=$(date +%s)
  if [ "${QUICK:-0}" = 1 ]; then
    LOADTEST_SHAPE=flat LOADTEST_REPEAT_RATIO=0.5 python3 -m locust -f loadtest/locustfile.py --headless \
      --host "$API" --csv "$OUT/$name" --csv-full-history -t 2m -u "$MAX_USERS" -r 10 >"$OUT/$name.log" 2>&1 || true
  else
    LOADTEST_SHAPE=ramp LOADTEST_REPEAT_RATIO=0.5 python3 -m locust -f loadtest/locustfile.py --headless \
      --host "$API" --csv "$OUT/$name" --csv-full-history >"$OUT/$name.log" 2>&1 || true
  fi
  end=$(date +%s)
  python3 loadtest/report.py --stats "$OUT/${name}_stats.csv" --title "$name ($n API replicas)" \
    --prometheus "$PROM" --start "$start" --end "$end" | tee "$OUT/$name.md"
done

echo
echo "Done. Compare $OUT/scale-*.md and paste the table into docs/perf-baseline.md (Phase 6 section)."
