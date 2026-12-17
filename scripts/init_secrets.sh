#!/usr/bin/env bash
# Creates ./secrets/* for docker-compose.secrets.yml. Safe to re-run: existing
# files are never overwritten (rotating a JWT secret logs everyone out; rotating
# the DB password must be done in Postgres too).
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p secrets

gen() { python3 -c 'import secrets; print(secrets.token_urlsafe(48))'; }

[ -f secrets/jwt_secret_key ] || { gen > secrets/jwt_secret_key; echo "created secrets/jwt_secret_key"; }
[ -f secrets/postgres_password ] || { gen > secrets/postgres_password; echo "created secrets/postgres_password (set the same password on the Postgres role)"; }

if [ ! -f secrets/openai_api_key ]; then
  read -r -s -p "OpenAI API key: " key; echo
  printf '%s' "$key" > secrets/openai_api_key
  echo "created secrets/openai_api_key"
fi
chmod 600 secrets/*
