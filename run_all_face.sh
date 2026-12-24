#!/bin/bash
set -e

DS=FaceDetection
EPOCHS=${EPOCHS:-30}
BATCH=${BATCH:-16}

mkdir -p results/face_detection/{logs,tables,figures,reports,checkpoints}

for seed in 42 123 2024; do
    echo "=== EdgeMTSC K=13 FaceDetection seed=$seed ==="
    python main.py --dataset $DS --ablation EdgeMTSC#K=13 --seed $seed \
        --epochs $EPOCHS --if-valid 1 --batch-size $BATCH \
        --checkpoint-dir results/face_detection/checkpoints/edgemtsc_k13 \
        2>&1 | tee results/face_detection/logs/face_edgemtsc_k13_seed${seed}.log
done

for seed in 42 123 2024; do
    echo "=== CNN1D FaceDetection seed=$seed ==="
    python main.py --dataset $DS --model cnn --seed $seed \
        --epochs $EPOCHS --if-valid 1 --batch-size $BATCH \
        --checkpoint-dir results/face_detection/checkpoints/cnn1d \
        2>&1 | tee results/face_detection/logs/face_cnn1d_seed${seed}.log
done

echo "=== FaceDetection −IMP ==="
python main.py --dataset $DS --ablation EdgeMTSC#K=13 --no-imp --seed 42 \
    --epochs $EPOCHS --if-valid 1 --batch-size $BATCH \
    --checkpoint-dir results/face_detection/checkpoints/abl_no_imp \
    2>&1 | tee results/face_detection/logs/face_abl_no_imp.log

echo "=== FaceDetection −MultiScale ==="
python main.py --dataset $DS --ablation EdgeMTSC#K=13 --no-multiscale --seed 42 \
    --epochs $EPOCHS --if-valid 1 --batch-size $BATCH \
    --checkpoint-dir results/face_detection/checkpoints/abl_no_ms \
    2>&1 | tee results/face_detection/logs/face_abl_no_ms.log

echo "=== FaceDetection K=5 ==="
python main.py --dataset $DS --ablation EdgeMTSC#K=5 --seed 42 \
    --epochs $EPOCHS --if-valid 1 --batch-size $BATCH \
    --checkpoint-dir results/face_detection/checkpoints/abl_k5 \
    2>&1 | tee results/face_detection/logs/face_abl_k5.log

echo "=== FaceDetection K=47 ==="
python main.py --dataset $DS --ablation EdgeMTSC#K=47 --seed 42 \
    --epochs $EPOCHS --if-valid 1 --batch-size $BATCH \
    --checkpoint-dir results/face_detection/checkpoints/abl_k47 \
    2>&1 | tee results/face_detection/logs/face_abl_k47.log

echo ""
echo "✅ FaceDetection: все прогоны завершены"
