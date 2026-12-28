#!/usr/bin/env bash
set -euo pipefail

output_root="${1:-benchmark-priority}"
config="$(pwd)/configs/experiments/materialized/exp01/chainalign-mac_test.toml"
matrix="$output_root/exp01/matrix.jsonl"
parent="$(pgrep -f '^python3 priority-stage/run_paper_priority_resumable.py' | head -n 1 || true)"
if [[ -z "$parent" ]]; then
  echo "priority runner is not active" >&2
  exit 2
fi

echo "watching parent=$parent for completed MAC matrix row"
while kill -0 "$parent" 2>/dev/null; do
  if [[ -f "$matrix" ]] && grep -Fq "\"config\": \"$config\"" "$matrix"; then
    echo "MAC matrix row is persisted; requesting queue pause"
    children="$(pgrep -P "$parent" -f '/usr/bin/python3 -m paper_experiments.runner run' || true)"
    if [[ -n "$children" ]]; then
      kill -INT $children 2>/dev/null || true
    fi
    kill -INT "$parent" 2>/dev/null || true
    echo "pause signal sent"
    exit 0
  fi
  sleep 0.05
done

echo "priority runner exited before MAC row was recorded" >&2
exit 1
