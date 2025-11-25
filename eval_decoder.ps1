#########################
# 사용자 설정
#########################

# 데이터 경로
$CLEAN_DIR = "D:\path\to\clean_eval"     # GT 이미지 폴더
$NOISE_DIR = "D:\path\to\noise_eval"     # 노이즈 이미지 폴더

# 학습된 체크포인트
$CKPT = "D:\path\to\results_ft\UNetImproved_decoder_ft\best_model.pth"

# 모델 설정
$ARCH      = "UNetImproved"   # "UNet", "RESNET", "UNetImproved"
$N_CHANNEL = 1
$N_FEATURE = 48

# layer 옵션: "all" / "L" / "U"
$LAYER = "all"

# 디바이스
$GPU_DEVICES = "0"

# 저장 옵션
$SAVE_DIR   = ".\eval_results"
$MAX_IMAGES = 0   # 0 이면 전체, 일부만 하고 싶으면 50 같은 숫자

#########################
# 실행
#########################

if ($MAX_IMAGES -gt 0) {
    python eval_decoder.py `
        --clean_data_dir $CLEAN_DIR `
        --noise_data_dir $NOISE_DIR `
        --ckpt $CKPT `
        --arch $ARCH `
        --n_channel $N_CHANNEL `
        --n_feature $N_FEATURE `
        --gpu_devices $GPU_DEVICES `
        --layer $LAYER `
        --save_dir $SAVE_DIR `
        --max_images $MAX_IMAGES `
        --save_images
}
else {
    python eval_decoder.py `
        --clean_data_dir $CLEAN_DIR `
        --noise_data_dir $NOISE_DIR `
        --ckpt $CKPT `
        --arch $ARCH `
        --n_channel $N_CHANNEL `
        --n_feature $N_FEATURE `
        --gpu_devices $GPU_DEVICES `
        --layer $LAYER `
        --save_dir $SAVE_DIR `
        --save_images
}
