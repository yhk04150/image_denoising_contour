#!/usr/bin/env bash

#########################
# 사용자 설정
#########################

# 데이터 경로
CLEAN_DATA_DIR="/data1/home/yhk04150/hynix/image_denoising/dataset/m1/syn/clean"
NOISE_DATA_DIR="/data1/home/yhk04150/hynix/image_denoising/dataset/m1/syn/noise"
# 학습된 체크포인트
CKPT="/data1/home/yhk04150/hynix/image_denoising/results_ft/UNetImproved_decoder_ft/best_model.pth"

# 모델 설정
ARCH="UNetImproved"   # UNet / RESNET / UNetImproved
N_CHANNEL=1
N_FEATURE=48

# layer 옵션: all / L / U
LAYER="all"

# 디바이스 (eval_decoder.py에 gpu_devices 인자 있음)
GPU_DEVICES="0"

# 저장 옵션
SAVE_DIR="./eval_results"
MAX_IMAGES=0          # 0 또는 비워두면 전체, 일부만 하고 싶으면 50 이런 식으로

#########################
# 실행
#########################

# max_images 사용 여부에 따라 분기
if [ "$MAX_IMAGES" -gt 0 ]; then
  python eval_decoder.py \
    --clean_data_dir $CLEAN_DATA_DIR \
    --noise_data_dir $NOISE_DATA_DIR \
    --ckpt $CKPT \
    --arch $ARCH \
    --n_channel $N_CHANNEL \
    --n_feature $N_FEATURE \
    --gpu_devices $GPU_DEVICES \
    --layer $LAYER \
    --save_dir $SAVE_DIR \
    --max_images $MAX_IMAGES \
    --save_images
else
  python eval_decoder.py \
    --clean_data_dir $CLEAN_DATA_DIR \
    --noise_data_dir $NOISE_DATA_DIR \
    --ckpt $CKPT \
    --arch $ARCH \
    --n_channel $N_CHANNEL \
    --n_feature $N_FEATURE \
    --gpu_devices $GPU_DEVICES \
    --layer $LAYER \
    --save_dir $SAVE_DIR \
    --save_images
fi
