#!/usr/bin/env bash
# Run every experiment for one profile, then build the reports.
#   scripts/run_all.sh small docker-cuda [extra llmbench run args...]
# Points already measured are skipped, so the script can be re-run after an interruption.
set -euo pipefail
PROFILE="${1:?profile: tiny|small|large|xl}"
RUNTIME="${2:?runtime: docker-cuda|docker-rocm|local}"
shift 2
cd "$(dirname "$0")/.."
for exp in experiments/*.yaml; do
  id="$(basename "$exp" .yaml)"
  echo "################ $id ($PROFILE, $RUNTIME)"
  llmbench run "$id" --profile "$PROFILE" --runtime "$RUNTIME" "$@" || echo "!!! $id failed, continuing"
done
llmbench report
