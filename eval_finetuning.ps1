#!/usr/bin/env pwsh

##############################
# 기본 설정
##############################

# 사용할 Python
$PYTHON = "python"

# 데이터 경로 (clean / noise 각각 폴더)
$CLEAN_DATA_DIR = "/data1/home/yhk04150/hynix/image_denoising/data/images/25kv"
$NOISE_DATA_DIR = "/data1/home/yhk04150/hynix/image_denoising/data/images/15kv"

# 평가할 checkpoint (finetuning에서 나온 best_model.pth 또는 epoch_adapter_XXX.pth)
$CKPT_PATH = "./results_ft/UNetImproved_adapter_ft/best_model.pth"

# 결과 저장 폴더
$SAVE_DIR = "./results_eval_unet_adapter"

# 사용할 GPU
$GPU_DEVICES = "4"

##############################
# 모델 설정 (finetuning이랑 동일하게)
##############################

$ARCH = "UNetImproved"    # UNet / RESNET / UNetImproved
$N_CHANNEL = 1            # grayscale
$N_FEATURE = 48
$ADAPTER_HIDDEN = 16

##############################
# 평가 옵션
##############################

# layer: all / L / U
$LAYER = "U"

# 앞에서 몇 개 이미지쌍만 평가할지 (None처럼 쓰고 싶으면 큰 값으로)
$MAX_EVAL_IMAGES = 50

# 이미지 저장 여부
$SAVE_IMAGES = $true

##############################
# 로그 디렉토리
##############################

if (-not (Test-Path "logs")) {
    New-Item -ItemType Directory -Path "logs" | Out-Null
}
$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"
$LOG_FILE = "logs/eval_adapter_${TIMESTAMP}.log"

##############################
# 옵션 플래그 구성
##############################

$EXTRA_ARGS = @()

if ($SAVE_IMAGES) {
    $EXTRA_ARGS += "--save_images"
}

##############################
# 평가 실행
##############################

Write-Host "=== Evaluation start ==="
Write-Host "Log file: $LOG_FILE"

# 기본 인자들 배열로 구성
$argsList = @(
    "eval_finetuning.py",
    "--clean_data_dir", $CLEAN_DATA_DIR,
    "--noise_data_dir", $NOISE_DATA_DIR,
    "--ckpt", $CKPT_PATH,
    "--save_dir", $SAVE_DIR,
    "--gpu_devices", $GPU_DEVICES,
    "--arch", $ARCH,
    "--n_channel", $N_CHANNEL,
    "--n_feature", $N_FEATURE,
    "--adapter_hidden", $ADAPTER_HIDDEN,
    "--layer", $LAYER,
    "--max_eval_images", $MAX_EVAL_IMAGES
) + $EXTRA_ARGS

# 실행 및 로그 리다이렉트 (추가 append 모드)
& $PYTHON @argsList *>> $LOG_FILE

Write-Host "=== Evaluation finished ==="
Write-Host "Saved to: $SAVE_DIR"
Write-Host "Log: $LOG_FILE"
