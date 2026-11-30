#!/usr/bin/env bash
# kallen/nao must equal what tools/vendor_from_hermes.py extracts from HERMES.
# Needs a HERMES checkout: set HERMES_ROOT. Skipped (not failed) without one.
set -u
cd "$(dirname "$0")/.."
if [ -z "${HERMES_ROOT:-}" ] || [ ! -d "$HERMES_ROOT/ergasterion/organon" ]; then
  echo "  SKIP  vendor check (set HERMES_ROOT to a HERMES checkout)"; exit 0
fi
python3 tools/vendor_from_hermes.py --hermes "$HERMES_ROOT" --check | sed 's/^/  /'
