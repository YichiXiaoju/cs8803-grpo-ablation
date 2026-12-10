#!/usr/bin/env bash
#SBATCH --account=cs
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
# Final held-out evaluation: run once per finished model, after all model choices are frozen.
#   sbatch scripts/eval_ice_1b_test.sbatch <run> <checkout>   # run = E2-s43, E4-K2, ... or "base"
set -euo pipefail
run="${1:?Specify a run name under runs/, or base}"
root="${2:?Specify the checkout directory}"
[[ "$run" =~ ^(base|E[0-8]C?(-K2|-L512|-MB16|-OP|-OPG|-TM)?(-s[0-9]+)?)$ ]] || exit 2
scratch="$(readlink -f "$HOME/scratch")"
study="$scratch/grpo-e0-ablation"
output="$study/test/$run"
python="$study/env/bin/python"
export HF_HOME="$study/hf"
export HF_DATASETS_CACHE="$study/datasets"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$output"
exec 9>"$output/.eval.lock"
flock -n 9
model="allenai/OLMo-2-0425-1B"
if [[ "$run" != base ]]; then
  "$python" -c 'import json, sys; r=json.load(open(sys.argv[1])); assert r["status"] == "budget_reached", r' "$study/runs/$run/summary.json"
  model="$study/runs/$run/model"
fi
cd "$root"
eval_config=configs/ice_olmo_grpo.yaml
[[ "$run" == *-L512* ]] && eval_config=configs/ice_olmo_grpo_L512.yaml
"$python" scripts/eval_ice_grpo.py --label "$run" --config "$eval_config" \
  --model "$model" --split test --questions 0 --output-dir "$output"
