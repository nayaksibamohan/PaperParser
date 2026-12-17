#!/usr/bin/env bash
# Deliberately trigger an alert to prove the pipeline works.
#   dlq        put a message in the dead-letter queue (fires DeadLetterQueueNotEmpty after ~1 min)
#   synthetic  post a fake alert straight to Alertmanager (tests routing/receivers only)
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-dlq}"

case "$mode" in
  dlq)
    docker compose exec -T localstack awslocal sqs send-message \
      --queue-url http://localhost:4566/000000000000/pdf-processing-dlq \
      --message-body '{"test":"fire-test-alert"}' >/dev/null
    echo "Sent a message to the DLQ. Watch http://localhost:9090/alerts (pending -> firing in ~1-2 min)"
    echo "and http://localhost:9093. Clear it afterwards with:"
    echo "  docker compose exec localstack awslocal sqs purge-queue --queue-url http://localhost:4566/000000000000/pdf-processing-dlq"
    ;;
  synthetic)
    curl -fsS -XPOST http://localhost:9093/api/v2/alerts -H 'Content-Type: application/json' -d '[{
      "labels": {"alertname": "SyntheticTestAlert", "severity": "warning"},
      "annotations": {"summary": "Synthetic alert from fire-test-alert.sh"}
    }]'
    echo; echo "Posted. See http://localhost:9093"
    ;;
  *) echo "usage: $0 [dlq|synthetic]" >&2; exit 2 ;;
esac
