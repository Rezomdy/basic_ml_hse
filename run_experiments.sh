#!/bin/bash
PY=/c/HSE_pr_hw/DL/hw_3/mantis/.venv/Scripts/python.exe
mkdir -p checkpoints results/{tables,figures,logs}

CONFIGS=(
  "full|--use_fbd --mag_learning --phase_learning --use_assln 0.1"
  "no_fbam|--use_assln 0.1"
  "no_scln|--use_fbd --mag_learning --phase_learning --use_assln 0"
)

for cfg in "${CONFIGS[@]}"; do
  name="${cfg%%|*}"; flags="${cfg##*|}"
  echo "=== TRAIN: $name ==="
  $PY code/train_source.py $flags --epochs 20 --max_per_subj 200 --lr 5e-4 \
      --out checkpoints/adftd_${name}.pt 2>&1 | tee results/logs/train_${name}.log
  echo "=== ZERO-SHOT: $name -> APAVA ==="
  $PY code/zero_shot_eval.py --ckpt checkpoints/adftd_${name}.pt \
      --out results/zero_shot_${name} 2>&1 | tee results/logs/zs_${name}.log
done

echo "=== ALL DONE ==="
