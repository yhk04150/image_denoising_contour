# ===== 사용자 설정 =====

# 데이터 경로
$CLEAN_DIR     = "D:\path\to\clean"          # 깨끗한 이미지 폴더
$NOISE_DIR     = "D:\path\to\noise"          # 노이즈 이미지 폴더
$PRETRAIN_CKPT = "D:\path\to\pretrained.pth" # base 모델 checkpoint

# 모델 설정
$ARCH      = "UNetImproved"  # "UNet", "RESNET", "UNetImproved"
$N_CHANNEL = 1
$N_FEATURE = 48

# 학습 관련
$LR                = 1e-4
$N_EPOCH           = 20
$BATCHSIZE         = 4
$NUM_WORKERS       = 4
$LAMBDA_GRAD       = 0.3
$LAMBDA_SSIM       = 0.05
$PATCH_SIZE        = 128
$PATCHES_PER_IMAGE = 16

# layer 옵션: "all" / "L" / "U"
$LAYER = "U"

# validation 이미지 저장 옵션 (항상 켜짐)
$NUM_SAVE_IMAGES = 5

# 기타
$LOG_NAME        = "UNetImproved_decoder_ft"
$SAVE_MODEL_PATH = ".\results_ft"
$GPU_DEVICES     = "0"         # CUDA_VISIBLE_DEVICES 값
$SCHEDULER       = "cosine"    # "none" / "cosine" / "plateau"

# ===== 실행 =====

python train_decoder.py `
    --clean_data_dir $CLEAN_DIR `
    --noise_data_dir $NOISE_DIR `
    --pretrained_ckpt $PRETRAIN_CKPT `
    --arch $ARCH `
    --n_channel $N_CHANNEL `
    --n_feature $N_FEATURE `
    --lr $LR `
    --n_epoch $N_EPOCH `
    --batchsize $BATCHSIZE `
    --num_workers $NUM_WORKERS `
    --lambda_grad $LAMBDA_GRAD `
    --lambda_ssim $LAMBDA_SSIM `
    --patch_size $PATCH_SIZE `
    --patches_per_image $PATCHES_PER_IMAGE `
    --layer $LAYER `
    --log_name $LOG_NAME `
    --save_model_path $SAVE_MODEL_PATH `
    --gpu_devices $GPU_DEVICES `
    --scheduler $SCHEDULER `
    --num_save_images $NUM_SAVE_IMAGES `
    --save_val_images