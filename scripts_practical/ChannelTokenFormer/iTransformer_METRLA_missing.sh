
#!/bin/bash
set -e

SAMPLING_PERIODS=$(printf "1.0 %.0s" {1..50})

CKPT_DIR=$1
MISSING=$2

python -u run.py \
  --task_name long_term_forecast \
  --is_training 0 \
  --model_id METRLA_12_12 \
  --model iTransformer \
  --data METRLA \
  --root_path ./results/data/raw/ \
  --data_path train.parquet \
  --features M \
  --target speed \
  --freq t \
  --seq_len 12 \
  --label_len 0 \
  --pred_len 12 \
  --sampling_periods $SAMPLING_PERIODS \
  --enc_in 50 \
  --dec_in 50 \
  --c_out 50 \
  --d_model 128 \
  --n_heads 8 \
  --e_layers 2 \
  --d_layers 1 \
  --d_ff 256 \
  --dropout 0.1 \
  --missing_mode "${3:-points}" \
  --missing_ratio "$MISSING" \
  --ckpt_dir "$CKPT_DIR" \
  --batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 5e-4 \
  --loss MSE \
  --use_gpu True \
  --gpu 0 \
  --gpu_type cuda \
  --checkpoints ./results/checkpoints/ \
  --num_workers 0 \
  --fix_seed 42 \
  --channel_subset 50 \
  --sample_subset 6000 \
  --subset_seed 0
