from __future__ import annotations
import os
import glob
import argparse
from typing import List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from arch_unet import UNet, RESNET, ImprovedUNet


# ==================== Argparse ====================

def parse_args():
    parser = argparse.ArgumentParser("Decoder-only model evaluation")

    parser.add_argument('--clean_data_dir', type=str, required=True,
                        help='Path to clean (GT) images directory.')
    parser.add_argument('--noise_data_dir', type=str, required=True,
                        help='Path to noisy input images directory.')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to trained checkpoint (e.g., best_model.pth).')

    parser.add_argument('--arch', type=str, default='UNetImproved',
                        choices=['UNet', 'RESNET', 'UNetImproved'])
    parser.add_argument('--n_channel', type=int, default=1)
    parser.add_argument('--n_feature', type=int, default=48)

    parser.add_argument('--gpu_devices', type=str, default='0',
                        help='CUDA_VISIBLE_DEVICES setting.')
    parser.add_argument('--layer', type=str, default='all',
                        help="Layer filter: all / L / U (case-insensitive).")

    # save options
    parser.add_argument('--save_dir', type=str, default='./eval_results',
                        help='Directory to save evaluation outputs.')
    parser.add_argument('--save_images', action='store_true',
                        help='Save denoised / gt / noisy images.')
    parser.add_argument('--max_images', type=int, default=None,
                        help='Evaluate at most N images (None = all).')

    args = parser.parse_args()

    # layer normalize
    layer_raw = args.layer.strip()
    if layer_raw.lower() == 'all':
        args.layer = 'all'
    elif layer_raw.lower() == 'l':
        args.layer = 'L'
    elif layer_raw.lower() == 'u':
        args.layer = 'U'
    else:
        raise ValueError("Invalid --layer value. Use one of: all, L, U (case-insensitive).")

    return args


# ==================== Utils ====================

def calculate_psnr(target: np.ndarray, ref: np.ndarray) -> float:
    """target: restored, ref: GT (both uint8)"""
    img1 = target.astype(np.float32)
    img2 = ref.astype(np.float32)
    diff = img1 - img2
    mse = np.mean(np.square(diff))
    if mse == 0:
        return 99.0
    psnr = 10.0 * np.log10(255.0 * 255.0 / mse)
    return float(psnr)


def validation_denoise_paths(clean_dataset_dir: str,
                             noise_data_dir: str,
                             layer: str = 'all'
                             ) -> Tuple[List[str], List[str]]:
    """
    clean_dataset_dir, noise_data_dir 에서 전체 파일 경로를 읽어서
    (옵션) layer 문자('L' 또는 'U')가 파일 이름에 포함된 것만 필터링한 뒤
    clean/noise 경로 리스트를 리턴.
    """
    clean_paths = sorted(glob.glob(os.path.join(clean_dataset_dir, '*')))
    noise_paths = sorted(glob.glob(os.path.join(noise_data_dir, '*')))

    if layer in ['L', 'U']:
        def _filter_by_layer(paths, layer_tag):
            filtered = []
            for p in paths:
                name = os.path.basename(p)
                if layer_tag in name:
                    filtered.append(p)
            return filtered

        clean_paths_layer = _filter_by_layer(clean_paths, layer)
        noise_paths_layer = _filter_by_layer(noise_paths, layer)

        if len(clean_paths_layer) == 0 or len(noise_paths_layer) == 0:
            print(f"[Warning] (eval) No images found for layer '{layer}'. Using all images.")
        else:
            clean_paths = clean_paths_layer
            noise_paths = noise_paths_layer
            print(f"[eval] Using only layer '{layer}' images: "
                  f"{len(clean_paths)} clean / {len(noise_paths)} noise")

    assert len(clean_paths) == len(noise_paths) and len(clean_paths) > 0, \
        "clean / noise 개수가 다르거나, 이미지가 없습니다."

    return clean_paths, noise_paths


def build_model(arch: str, n_channel: int, n_feature: int) -> nn.Module:
    if arch == 'UNet':
        net = UNet(in_nc=n_channel, out_nc=n_channel, n_feature=n_feature,
                   blindspot=False, zero_last=False)
    elif arch == 'RESNET':
        net = RESNET(in_nc=n_channel, out_nc=n_channel, n_feature=n_feature,
                     blindspot=False, zero_last=False)
    elif arch == 'UNetImproved':
        net = ImprovedUNet(in_nc=n_channel, out_nc=n_channel, n_feature=n_feature)
    else:
        raise ValueError(f'Unknown arch: {arch}')
    return net


def load_checkpoint(model: nn.Module, ckpt_path: str, map_location='cpu'):
    print(f"[eval] Loading checkpoint from: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=map_location)
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    # DataParallel prefix 제거
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f'[eval][Warning] Missing keys: {missing}')
    if unexpected:
        print(f'[eval][Warning] Unexpected keys: {unexpected}')
    print("[eval] Checkpoint loaded.")


# ==================== Main Eval ====================

def main():
    opt = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_devices
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[eval] Using device: {device}")

    # 경로 준비
    os.makedirs(opt.save_dir, exist_ok=True)

    clean_paths, noise_paths = validation_denoise_paths(
        opt.clean_data_dir, opt.noise_data_dir, layer=opt.layer
    )

    # max_images 제한
    if opt.max_images is not None:
        clean_paths = clean_paths[:opt.max_images]
        noise_paths = noise_paths[:opt.max_images]

    # 모델 준비
    model = build_model(opt.arch, opt.n_channel, opt.n_feature)
    load_checkpoint(model, opt.ckpt, map_location=device)
    model.to(device)
    model.eval()

    psnrs = []

    print(f"[eval] #pairs = {len(clean_paths)}")
    for idx, (c_path, n_path) in enumerate(zip(clean_paths, noise_paths)):
        # ===== 이미지 읽기 =====
        try:
            im_clean = Image.open(c_path).convert('L')
            im_noisy = Image.open(n_path).convert('L')
        except Exception as e:
            print(f"[eval] Skip pair (cannot open): {c_path}, {n_path} ({e})")
            continue

        clean_np = np.array(im_clean, dtype=np.float32)
        noisy_np = np.array(im_noisy, dtype=np.float32)

        clean_uint8 = np.clip(clean_np, 0, 255).astype(np.uint8)
        noisy_uint8 = np.clip(noisy_np, 0, 255).astype(np.uint8)

        # ===== 모델 입력 준비 =====
        noisy_im = noisy_uint8.astype(np.float32) / 255.0
        noisy_tensor = torch.from_numpy(noisy_im).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(noisy_tensor)
            # (1,1,H,W) → (H,W)
            pred_gray = pred.squeeze(0).squeeze(0).cpu().numpy()

        # 네트워크 출력이 [0,1]이라고 가정하고 0~255로 변환
        pred255 = np.clip(pred_gray * 255.0 + 0.5, 0, 255).astype(np.uint8)

        psnr = calculate_psnr(pred255, clean_uint8)
        psnrs.append(psnr)

        print(f"[{idx+1:04d}/{len(clean_paths):04d}] "
              f"PSNR = {psnr:.2f} dB | {os.path.basename(n_path)}")

        # ===== 이미지 저장 =====
        if opt.save_images:
            base_name = os.path.splitext(os.path.basename(n_path))[0]
            out_dir = opt.save_dir
            os.makedirs(out_dir, exist_ok=True)

            Image.fromarray(pred255, mode='L').save(
                os.path.join(out_dir, f'{base_name}_denoised.tif')
            )
            Image.fromarray(clean_uint8, mode='L').save(
                os.path.join(out_dir, f'{base_name}_gt.tif')
            )
            Image.fromarray(noisy_uint8, mode='L').save(
                os.path.join(out_dir, f'{base_name}_noisy.tif')
            )

    if len(psnrs) == 0:
        print("[eval] No valid images evaluated.")
        return

    mean_psnr = float(np.mean(psnrs))
    print("=======================================")
    print(f"[eval] Mean PSNR over {len(psnrs)} images: {mean_psnr:.2f} dB")
    print("=======================================")


if __name__ == '__main__':
    main()
