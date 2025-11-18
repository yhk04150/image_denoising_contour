from __future__ import annotations
import os
import glob
import argparse
import json
from typing import Optional, List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from tqdm import tqdm

from arch_unet import UNet, RESNET, ImprovedUNet
from adapter import DenoiserWithAdapter


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DenoiserWithAdapter on full images")

    parser.add_argument('--clean_data_dir', type=str, required=True,
                        help='Path to clean images directory.')
    parser.add_argument('--noise_data_dir', type=str, required=True,
                        help='Path to noisy images directory.')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to trained adapter checkpoint (best_model.pth, epoch_adapter_XXX.pth, etc.)')

    parser.add_argument('--save_dir', type=str, default='./results_eval',
                        help='Directory to save evaluation outputs (images + metrics).')
    parser.add_argument('--save_images', action='store_true',
                        help='If set, save predicted / clean / noisy images as PNG.')

    parser.add_argument('--gpu_devices', type=str, default='0',
                        help='CUDA_VISIBLE_DEVICES setting, e.g. "0" or "0,1"')
    parser.add_argument('--arch', type=str, default='UNetImproved',
                        choices=['UNet', 'RESNET', 'UNetImproved'])
    parser.add_argument('--n_channel', type=int, default=1,
                        help='Number of channels (should be 1 for current grayscale setup)')
    parser.add_argument('--n_feature', type=int, default=48)
    parser.add_argument('--adapter_hidden', type=int, default=16)

    # layer / 이미지 개수 제한
    parser.add_argument('--layer', type=str, default='all',
                        help="Layer filter: all / L / U (case-insensitive).")
    parser.add_argument('--max_eval_images', type=int, default=None,
                        help='Evaluate only first N image pairs (None = all).')

    args = parser.parse_args()

    # layer 인자 정리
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


def calculate_psnr(target: np.ndarray, ref: np.ndarray) -> float:
    """target, ref: uint8 [H, W]"""
    img1 = target.astype(np.float32)
    img2 = ref.astype(np.float32)
    diff = img1 - img2
    mse = np.mean(np.square(diff))
    if mse == 0:
        return 99.0
    psnr = 10.0 * np.log10(255.0 * 255.0 / mse)
    return float(psnr)


def build_base_model(arch: str, n_channel: int, n_feature: int) -> nn.Module:
    if arch == 'UNet':
        net = UNet(in_nc=n_channel, out_nc=n_channel, n_feature=n_feature)
    elif arch == 'RESNET':
        net = RESNET(in_nc=n_channel, out_nc=n_channel, n_feature=n_feature)
    elif arch == 'UNetImproved':
        net = ImprovedUNet(in_nc=n_channel, out_nc=n_channel, n_feature=n_feature)
    else:
        raise ValueError(f'Unknown arch: {arch}')
    return net


def collect_image_pairs(clean_dir: str,
                        noise_dir: str,
                        layer: str = 'all',
                        max_images: Optional[int] = None) -> Tuple[List[str], List[str]]:
    """
    clean_dir, noise_dir 내의 파일들을 정렬하고,
    layer 옵션('L', 'U', 'all')에 따라 필터링해서
    clean/noise 경로 리스트 쌍을 리턴.
    """
    clean_paths = sorted(glob.glob(os.path.join(clean_dir, '*')))
    noise_paths = sorted(glob.glob(os.path.join(noise_dir, '*')))

    if layer in ['L', 'U']:
        def _filter_by_layer(paths, layer_tag):
            filtered = []
            for p in paths:
                name = os.path.basename(p)
                # 파일 이름에 문자 'L' 또는 'U' 가 포함되면 선택
                if layer_tag in name:
                    filtered.append(p)
            return filtered

        clean_paths_layer = _filter_by_layer(clean_paths, layer)
        noise_paths_layer = _filter_by_layer(noise_paths, layer)

        if len(clean_paths_layer) == 0 or len(noise_paths_layer) == 0:
            print(f"[Warning] No images found for layer '{layer}'. Using all images instead.")
        else:
            clean_paths = clean_paths_layer
            noise_paths = noise_paths_layer
            print(f"[Eval] Using only layer '{layer}' images: "
                  f"{len(clean_paths)} clean / {len(noise_paths)} noise")

    if max_images is not None:
        clean_paths = clean_paths[:max_images]
        noise_paths = noise_paths[:max_images]

    assert len(clean_paths) == len(noise_paths) and len(clean_paths) > 0, \
        "clean/noise image counts must match and > 0"

    return clean_paths, noise_paths


def main():
    opt = parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_devices
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(opt.save_dir, exist_ok=True)

    # Save eval config
    with open(os.path.join(opt.save_dir, 'eval_config.json'), 'w') as f:
        json.dump(vars(opt), f, indent=2)

    # 1) 이미지 경로 모으기
    clean_paths, noise_paths = collect_image_pairs(
        opt.clean_data_dir,
        opt.noise_data_dir,
        layer=opt.layer,
        max_images=opt.max_eval_images
    )
    print(f"[Eval] Total pairs: {len(clean_paths)}")

    # 2) 모델 구성 및 checkpoint 로드
    print("[Eval] Building model...")
    base_model = build_base_model(opt.arch, opt.n_channel, opt.n_feature)
    model = DenoiserWithAdapter(
        base_model=base_model,
        in_channels=opt.n_channel,
        hidden_channels=opt.adapter_hidden,
        freeze_base=False,
        use_no_grad_for_base=False
    )

    ckpt = torch.load(opt.ckpt, map_location=device)
    state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()

    # 3) 평가 루프
    psnr_list = []
    results = []

    if opt.save_images:
        pred_dir = os.path.join(opt.save_dir, 'pred')
        gt_dir = os.path.join(opt.save_dir, 'gt')
        noisy_dir = os.path.join(opt.save_dir, 'noisy')
        os.makedirs(pred_dir, exist_ok=True)
        os.makedirs(gt_dir, exist_ok=True)
        os.makedirs(noisy_dir, exist_ok=True)

    print("[Eval] Start evaluating...")

    with torch.no_grad():
        for idx, (clean_path, noisy_path) in enumerate(
                tqdm(list(zip(clean_paths, noise_paths)), total=len(clean_paths))):

            # --- Load images as 1-channel (L) ---
            im_clean = Image.open(clean_path).convert('L')
            im_noisy = Image.open(noisy_path).convert('L')

            clean_np = np.array(im_clean, dtype=np.uint8)   # [H, W]
            noisy_np = np.array(im_noisy, dtype=np.uint8)   # [H, W]

            # Normalize to [0,1] float
            noisy_norm = noisy_np.astype(np.float32) / 255.0

            # [H,W] -> [1,1,H,W]
            noisy_tensor = torch.from_numpy(noisy_norm).unsqueeze(0).unsqueeze(0).to(device)

            # Forward
            pred = model(noisy_tensor)          # [1,1,H,W] expected
            pred_gray = pred.squeeze(0).squeeze(0).cpu().numpy()  # [H, W]

            pred255 = np.clip(pred_gray * 255.0 + 0.5, 0, 255).astype(np.uint8)

            # PSNR
            psnr = calculate_psnr(pred255, clean_np)
            psnr_list.append(psnr)

            results.append({
                'index': idx,
                'clean_path': clean_path,
                'noise_path': noisy_path,
                'psnr': psnr
            })

            # Save images (1-channel)
            if opt.save_images:
                base_name = os.path.splitext(os.path.basename(clean_path))[0]
                Image.fromarray(pred255, mode='L').save(
                    os.path.join(pred_dir, f'{base_name}_pred.png')
                )
                Image.fromarray(clean_np, mode='L').save(
                    os.path.join(gt_dir, f'{base_name}_gt.png')
                )
                Image.fromarray(noisy_np, mode='L').save(
                    os.path.join(noisy_dir, f'{base_name}_noisy.png')
                )

    mean_psnr = float(np.mean(psnr_list))
    print(f"\n=== Evaluation complete ===")
    print(f"Mean PSNR over {len(psnr_list)} images: {mean_psnr:.2f} dB")

    # Save metrics
    metrics = {
        'mean_psnr': mean_psnr,
        'num_images': len(psnr_list),
        'results': results,
    }
    with open(os.path.join(opt.save_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"Metrics saved to {os.path.join(opt.save_dir, 'metrics.json')}")


if __name__ == '__main__':
    main()
