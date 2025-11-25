#!/bin/bash

##############################
# 기본 설정
##############################

# 사용할 Python
PYTHON=python

# 데이터 경로 (clean / noise 각각 폴더)
CLEAN_DATA_DIR="/data1/home/yhk04150/hynix/image_denoising/dataset/m1/syn/clean"
NOISE_DATA_DIR="/data1/home/yhk04150/hynix/image_denoising/dataset/m1/syn/noise"

# A-domain에서 미리 학습해둔 베이스 모델 weight (.pth)
PRETRAINED_CKPT="/data1/home/yhk04150/hynix/image_denoising/results/UNetImproved/2025-09-02-12-28/epoch_model_009.pth"

# 결과 저장 폴더
SAVE_DIR="./results_ft"

# 로그/모델 이름 (결과 폴더 안에 디렉토리 이름으로도 사용됨)
LOG_NAME="UNetImproved_adapter_ft"

# 사용할 GPU (여러 개면 "0,1" 이런 식으로)
GPU_DEVICES="4"


ADAPTER_TYPE="preserve"       # ← 필수! attention → preserve
ADAPTER_HIDDEN=48             # ← 32 or 48 강력 추천 (16은 너무 약함)
LAMBDA_CONSISTENCY=0.2        # ← GT 구조 보존에 가장 중요!
USE_CONSISTENCY_LOSS=true     # ← 이 플래그 안 넣으면 consistency loss 안 켜짐


##############################
# 학습 하이퍼파라미터
##############################

ARCH="UNetImproved"   # UNet / RESNET / UNetImproved 중 선택
N_CHANNEL=1           # 채널 수 (흑백=1, RGB=3)
N_FEATURE=48
BATCHSIZE=4
N_EPOCH=30
# layer: all / L / U
LAYER="U"
PATCH_SIZE=128
PATCHES_PER_IMAGE=16

LR=1e-4
LAMBDA_GRAD=0.1

# 스케줄러: none / cosine / plateau
SCHEDULER="cosine"

# 워밍업 에폭 수
WARMUP_EPOCHS=0

# gradient clipping (안 쓰려면 0.0)
GRAD_CLIP=0.0

# 혼합정밀도/EMA 사용 여부
USE_MIXED_PRECISION=true
USE_EMA=true
EMA_DECAY=0.999

# 손실 관련
LOSS_TYPE="l1"        # l1 / l2 / smooth_l1 / charbonnier
LAMBDA_SSIM=0.0       # SSIM loss 쓰려면 > 0 으로

# 저장/조기 종료
SAVE_EVERY=1          # 몇 epoch마다 validation + ckpt 저장할지 (20이면 마지막 한 번만)
SAVE_BEST_ONLY=true   # best model만 저장할지
EARLY_STOPPING=0      # 0이면 early stopping 안씀, 아니면 patience

# dataset / validation 관련
MAX_TRAIN_IMAGES=50      # 앞에서부터 50장만 사용
SAVE_VAL_IMAGES=true     # validation 이미지 저장 여부
NUM_SAVE_IMAGES=5        # validation에서 몇 장까지 저장할지

##############################
# 로그 디렉토리
##############################

mkdir -p logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/${LOG_NAME}_${TIMESTAMP}.log"

##############################
# 옵션 플래그 구성
##############################

EXTRA_ARGS=""

# mixed precision
if [ "$USE_MIXED_PRECISION" = true ]; then
  EXTRA_ARGS="${EXTRA_ARGS} --mixed_precision"
fi

# EMA
if [ "$USE_EMA" = true ]; then
  EXTRA_ARGS="${EXTRA_ARGS} --ema --ema_decay ${EMA_DECAY}"
fi

# save_best_only
if [ "$SAVE_BEST_ONLY" = true ]; then
  EXTRA_ARGS="${EXTRA_ARGS} --save_best_only"
fi

# validation 이미지 저장 옵션
if [ "$SAVE_VAL_IMAGES" = true ]; then
  EXTRA_ARGS="${EXTRA_ARGS} --save_val_images --num_save_images ${NUM_SAVE_IMAGES}"
fi

##############################
# 학습 실행
##############################

echo "=== Training adapter model start ==="
echo "Log file: ${LOG_FILE}"

$PYTHON finetuning.py \
  --clean_data_dir "${CLEAN_DATA_DIR}" \
  --noise_data_dir "${NOISE_DATA_DIR}" \
  --pretrained_ckpt "${PRETRAINED_CKPT}" \
  --save_model_path "${SAVE_DIR}" \
  --log_name "${LOG_NAME}" \
  --gpu_devices "${GPU_DEVICES}" \
  --arch "${ARCH}" \
  --n_channel ${N_CHANNEL} \
  --n_feature ${N_FEATURE} \
  --lr ${LR} \
  --layer ${LAYER} \
  --n_epoch ${N_EPOCH} \
  --batchsize ${BATCHSIZE} \
  --patch_size ${PATCH_SIZE} \
  --patches_per_image ${PATCHES_PER_IMAGE} \
  --lambda_grad ${LAMBDA_GRAD} \
  --scheduler "${SCHEDULER}" \
  --warmup_epochs ${WARMUP_EPOCHS} \
  --gradient_clip ${GRAD_CLIP} \
  --loss_type "${LOSS_TYPE}" \
  --lambda_ssim ${LAMBDA_SSIM} \
  --save_every ${SAVE_EVERY} \
  --early_stopping ${EARLY_STOPPING} \
  --max_train_images ${MAX_TRAIN_IMAGES} \
  ${EXTRA_ARGS} \
  > "${LOG_FILE}" 2>&1

echo "=== Training finished ==="
