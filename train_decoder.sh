#!/usr/bin/env bash

# 데이터 경로 (clean / noise 각각 폴더)
CLEAN_DATA_DIR="/data1/home/yhk04150/hynix/image_denoising/dataset/m1/syn/clean"
NOISE_DATA_DIR="/data1/home/yhk04150/hynix/image_denoising/dataset/m1/syn/noise"

# A-domain에서 미리 학습해둔 베이스 모델 weight (.pth)
PRETRAINED_CKPT="/data1/home/yhk04150/hynix/image_denoising/results/UNetImproved/2025-09-02-12-28/epoch_model_009.pth"

ARCH="UNetImproved"
N_CHANNEL=1
N_FEATURE=48

LAMBDA_GRAD=0.3
LAMBDA_SSIM=0.05

SAVE_VAL_IMAGES="--save_val_images"
NUM_SAVE_IMAGES=5

LOG_NAME="UNetImproved_decoder_ft"

# ===== 실행 =====
python train_decoder.py \
  --clean_data_dir ${CLEAN_DATA_DIR} \
  --noise_data_dir ${NOISE_DATA_DIR} \
  --pretrained_ckpt ${PRETRAINED_CKPT} \
  --arch ${ARCH} \
  --n_channel ${N_CHANNEL} \
  --n_feature ${N_FEATURE} \
  --lambda_grad ${LAMBDA_GRAD} \
  --lambda_ssim ${LAMBDA_SSIM} \
  --layer "U" \
  ${SAVE_VAL_IMAGES} \
  --num_save_images ${NUM_SAVE_IMAGES} \
  --log_name ${LOG_NAME}
