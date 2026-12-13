#!/usr/bin/env bash
# Reproduce Table 1 (main comparison) of the paper.
#
# Usage (from the repository root):
#   bash scripts/run_table1.sh                                   # everything, seed 42
#   METHODS="fedeas uniform missing_only" bash scripts/run_table1.sh
#   SETTINGS="c10_k20_a0.1 c100_k20_a0.1" SEEDS="42 1 2" bash scripts/run_table1.sh
#
# Runs are sequential: each run regenerates the data partition under data/<dataset>/,
# so do not launch two copies of this script in the same checkout at once.
#
# Outputs: out/table1/<setting>/<method>/seed<seed>/
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-42}"
METHODS="${METHODS:-fedavg fedprox scaffold moon fedgen fedmix uniform missing_only fedeas}"
DDPM_DIR="${DDPM_DIR:-checkpoints/ddpm}"

# setting -> "dataset client_num alpha join_ratio matched_budget fedeas_beta"
# matched_budget is the total number of samples FedEAS generates in that setting;
# Uniform and Missing-only spend exactly this budget.
declare -A SETTING_ARGS=(
  [c10_k20_a0.05]="cifar10  20  0.05 0.5 18080 12"
  [c10_k20_a0.1]="cifar10   20  0.1  0.5 13435 12"
  [c10_k20_a0.3]="cifar10   20  0.3  0.5 5675  12"
  [c10_k100_a0.05]="cifar10 100 0.05 0.1 36697 12"
  [c10_k100_a0.1]="cifar10  100 0.1  0.1 33650 12"
  [c10_k100_a0.3]="cifar10  100 0.3  0.1 15666 12"
  [c100_k20_a0.1]="cifar100 20  0.1  0.5 29639 8"
  [c100_k100_a0.1]="cifar100 100 0.1 0.1 74005 12"
)
SETTINGS="${SETTINGS:-c10_k20_a0.05 c10_k20_a0.1 c10_k20_a0.3 c10_k100_a0.05 c10_k100_a0.1 c10_k100_a0.3 c100_k20_a0.1 c100_k100_a0.1}"

for setting in $SETTINGS; do
  if [[ -z "${SETTING_ARGS[$setting]+x}" ]]; then
    echo "Unknown setting: $setting" >&2
    exit 1
  fi
  read -r dataset client_num alpha join_ratio budget beta <<<"${SETTING_ARGS[$setting]}"
  ddpm="${DDPM_DIR}/${dataset}.pt"

  for seed in $SEEDS; do
    for method in $METHODS; do
      echo "=== ${setting} | ${method} | seed ${seed} ==="

      # Dirichlet label-skew partition (the partition seed varies; common.seed stays 42).
      extra=()
      [[ "$dataset" == "cifar100" ]] && extra+=(--super_class 0)
      "$PYTHON" generate_data.py -d "$dataset" -a "$alpha" -cn "$client_num" \
        --seed "$seed" -sp sample -tr 0.25 -vr 0.0 -ms 10 -pd 0 "${extra[@]}"

      overrides=(
        "method=${method}"
        "dataset.name=${dataset}"
        "common.join_ratio=${join_ratio}"
        "hydra.run.dir=./out/table1/${setting}/${method}/seed${seed}"
      )
      case "$method" in
        fedeas)
          overrides+=("fedeas.beta=${beta}" "fedeas.ddpm_model_path=${ddpm}") ;;
        uniform)
          overrides+=("uniform.total_budget=${budget}" "uniform.ddpm_model_path=${ddpm}") ;;
        missing_only)
          overrides+=("missing_only.budget=${budget}" "missing_only.ddpm_model_path=${ddpm}") ;;
      esac

      "$PYTHON" main.py "${overrides[@]}"
    done
  done
done
