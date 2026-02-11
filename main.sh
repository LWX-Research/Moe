#!/usr/bin/env bash
set -euo pipefail

CONDA_BASE="$(conda info --base 2>/dev/null || true)"
if [[ -n "${CONDA_BASE}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1090
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate moceir
else
  echo "[WARN] conda.sh not found, continue with current Python environment."
fi


nohup python main.py \
  --model MoCE_IR_S \
  --epochs 120 \
  --batch_size 16 \
  --lr 2e-4 \
  --de_type any_name \
  --trainset CDD11_all \
  --loss_type fft \
  --patch_size 128 \
  --balance_loss_weight 0.01 \
  --fft_loss_weight 0.1 \
  --num_workers 8 \
  --accum_grad 1 \
  --benchmarks cdd11 \
  --data_dir /media/cxhlab/data/data/lwx/Metalens/dataset/cdd11 \
  --val_every_n_epochs 20 \
  --num_gpus 2 \
  --find_unused_parameters \
  --save_results \
  > main_nohup.out 2>&1 &
