#!/usr/bin/env pwsh

##############################
# 기본 설정
##############################

# 사용할 Python
$PYTHON = "python"

# 데이터 경로 (clean / noise 각각 폴더)
$CLEAN_DATA_DIR = "/data1/home/yhk04150/hynix/image_denoising/data/images/25kv"
$NOISE_DATA_DIR = "/data1/home/yhk04150/hynix/image_denoising/data/images/15kv"

# A-domain에서 미리 학습해둔 베이스 모델 weight (.pth)
$PRETRAINED_CKPT = "/data1/home/yhk04150/hynix/image_denoising/results/UNetImproved/2025-09-02-12-28/epoch_model_009.pth"

# 결과 저장 폴더
$SAVE_DIR = "./results_ft"

# 로그/모델 이름 (결과 폴더 안에 디렉토리 이름으로도 사용됨)
$LOG_NAME = "UNetImproved_adapter_ft"

# 사용할 GPU (여러 개면 "0,1" 이런 식으로)
$GPU_DEVICES = "4"

##############################
# 학습 하이퍼파라미터
##############################

$ARCH = "UNetImproved"    # UNet / RESNET / UNetImproved 중 선택
$N_CHANNEL = 1            # 채널 수 (흑백=1, RGB=3)
$N_FEATURE = 48
$BATCHSIZE = 4
$N_EPOCH = 30

# layer: all / L / U
$LAYER = "U"

$PATCH_SIZE = 128
$PATCHES_PER_IMAGE = 16

$LR = 1e-4
$LAMBDA_GRAD = 0.1

# 스케줄러: none / cosine / plateau
$SCHEDULER = "cosine"

# 워밍업 에폭 수
$WARMUP_EPOCHS = 0

# gradient clipping (안 쓰려면 0.0)
$GRAD_CLIP = 0.0

# 혼합정밀도/EMA 사용 여부
$USE_MIXED_PRECISION = $true
$USE_EMA = $true
$EMA_DECAY = 0.999

# 손실 관련
$LOSS_TYPE = "l1"        # l1 / l2 / smooth_l1 / charbonnier
$LAMBDA_SSIM = 0.0       # SSIM loss 쓰려면 > 0 으로

# 저장/조기 종료
$SAVE_EVERY = 1          # 몇 epoch마다 validation + ckpt 저장할지
$SAVE_BEST_ONLY = $true  # best model만 저장할지
$EARLY_STOPPING = 0      # 0이면 early stopping 안씀, 아니면 patience

# dataset / validation 관련
$MAX_TRAIN_IMAGES = 50      # 앞에서부터 50장만 사용
$SAVE_VAL_IMAGES = $true    # validation 이미지 저장 여부
$NUM_SAVE_IMAGES = 5        # validation에서 몇 장까지 저장할지

##############################
# 로그 디렉토리
##############################

if (-not (Test-Path "logs")) {
    New-Item -ItemType Directory -Path "logs" | Out-Null
}
$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"
$LOG_FILE = "logs/${LOG_NAME}_${TIMESTAMP}.log"

##############################
# 옵션 플래그 구성
##############################

# PowerShell에서는 배열로 args를 모아두는 게 편함
$EXTRA_ARGS = @()

if ($USE_MIXED_PRECISION) {
    $EXTRA_ARGS += "--mixed_precision"
}

if ($USE_EMA) {
    $EXTRA_ARGS += "--ema"
    $EXTRA_ARGS += "--ema_decay"
    $EXTRA_ARGS += $EMA_DECAY
}

if ($SAVE_BEST_ONLY) {
    $EXTRA_ARGS += "--save_best_only"
}

if ($SAVE_VAL_IMAGES) {
    $EXTRA_ARGS += "--save_val_images"
    $EXTRA_ARGS += "--num_save_images"
    $EXTRA_ARGS += $NUM_SAVE_IMAGES
}

##############################
# 학습 실행
##############################

Write-Host "=== Training adapter model start ==="
Write-Host "Log file: $LOG_FILE"

# 기본 인자들 배열로 구성
$argsList = @(
    "finetuning.py",
    "--clean_data_dir", $CLEAN_DATA_DIR,
    "--noise_data_dir", $NOISE_DATA_DIR,
    "--pretrained_ckpt", $PRETRAINED_CKPT,
    "--save_model_path", $SAVE_DIR,
    "--log_name", $LOG_NAME,
    "--gpu_devices", $GPU_DEVICES,
    "--arch", $ARCH,
    "--n_channel", $N_CHANNEL,
    "--n_feature", $N_FEATURE,
    "--lr", $LR,
    "--layer", $LAYER,
    "--n_epoch", $N_EPOCH,
    "--batchsize", $BATCHSIZE,
    "--patch_size", $PATCH_SIZE,
    "--patches_per_image", $PATCHES_PER_IMAGE,
    "--lambda_grad", $LAMBDA_GRAD,
    "--scheduler", $SCHEDULER,
    "--warmup_epochs", $WARMUP_EPOCHS,
    "--gradient_clip", $GRAD_CLIP,
    "--loss_type", $LOSS_TYPE,
    "--lambda_ssim", $LAMBDA_SSIM,
    "--save_every", $SAVE_EVERY,
    "--early_stopping", $EARLY_STOPPING,
    "--max_train_images", $MAX_TRAIN_IMAGES
) + $EXTRA_ARGS

# 실행 및 로그 리다이렉트
& $PYTHON @argsList *>> $LOG_FILE

Write-Host "=== Training finished ==="
