#!/bin/bash
# Run on an ICE login node. Packs every finished run's evaluation records and training
# summaries (no weights) into one archive for scripts/analyze_ice_1b_results.py.
#   bash scripts/collect_ice_1b_results.sh [archive.tgz]
set -euo pipefail
scratch="$(readlink -f "$HOME/scratch")"
study="$scratch/grpo-e0-ablation"
# The seed-42 E0 run was trained by scripts/train_ice_grpo.py and archived separately.
e0="${E0_VALIDATION:-$scratch/cs8803-shared-results/80-10-10/full-epoch-7034-validation.json}"
out="$(readlink -f "${1:-$study/ice-1b-results.tgz}")"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/validation" "$stage/test" "$stage/runs"
cp "$e0" "$stage/validation/E0-validation.json"
for f in "$study"/validation/*/*-validation.json; do cp "$f" "$stage/validation/"; done
shopt -s nullglob
for f in "$study"/test/*/*-test.json; do cp "$f" "$stage/test/"; done
for run in "$study"/runs/*/; do
  name="$(basename "$run")"
  [[ "$name" == *smoke* ]] && continue
  [[ -f "$run/summary.json" ]] || continue
  mkdir -p "$stage/runs/$name"
  for f in summary.json manifest.json trainer_state-final.json; do
    [[ -f "$run/$f" ]] && cp "$run/$f" "$stage/runs/$name/"
  done
  # Seed runs keep their log history only inside the newest checkpoint.
  if [[ ! -f "$stage/runs/$name/trainer_state-final.json" ]]; then
    last="$(ls -d "$run"/trainer/checkpoint-*/ 2>/dev/null | sort -V | tail -1)"
    [[ -n "$last" ]] && cp "$last/trainer_state.json" "$stage/runs/$name/trainer_state-final.json"
  fi
done
tar czf "$out" -C "$stage" .
echo "$out"
