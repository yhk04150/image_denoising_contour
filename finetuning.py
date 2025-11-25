from __future__ import annotations
import os
import time
import glob
import argparse
import datetime
from typing import Optional
import json

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from arch_unet import UNet, RESNET, ImprovedUNet
from adapter import DenoiserWithAdapter
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clean_data_dir', type=str, required=True,
                        help='Path to clean images directory.')
    parser.add_argument('--noise_data_dir', type=str, required=True,
                        help='Path to noisy images directory.')
    parser.add_argument('--pretrained_ckpt', type=str, required=True,
                        help='Checkpoint of the base model trained on A-domain.')
    parser.add_argument('--arch', type=str, default='UNetImproved',
                        choices=['UNet', 'RESNET', 'UNetImproved'])
    parser.add_argument('--save_model_path', type=str, default='./results_ft')
    parser.add_argument('--log_name', type=str, default='UNetImproved_adapter_ft')
    parser.add_argument('--gpu_devices', default='0', type=str)
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--n_feature', type=int, default=48)
    parser.add_argument('--n_channel', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n_epoch', type=int, default=20)
    parser.add_argument('--batchsize', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--adapter_hidden', type=int, default=16)

    # 컨투어/엣지 강화
    parser.add_argument('--lambda_grad', type=float, default=0.3,
                        help='Weight for gradient (edge) loss. Higher → sharper contours.')
    parser.add_argument('--save_every', type=int, default=1)
    parser.add_argument('--patch_size', type=int, default=128)
    parser.add_argument('--patches_per_image', type=int, default=16)

    # Advanced training features
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['none', 'cosine', 'plateau'],
                        help='Learning rate scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=0,
                        help='Warmup epochs for learning rate')
    parser.add_argument('--gradient_clip', type=float, default=0.0,
                        help='Gradient clipping value (0 to disable)')
    parser.add_argument('--mixed_precision', action='store_true',
                        help='Use mixed precision training (FP16)')
    parser.add_argument('--ema', action='store_true',
                        help='Use Exponential Moving Average of weights')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay rate')

    # Loss functions
    parser.add_argument('--loss_type', type=str, default='l1',
                        choices=['l1', 'l2', 'smooth_l1', 'charbonnier'],
                        help='Main reconstruction loss')
    parser.add_argument('--lambda_ssim', type=float, default=0.05,
                        help='Weight for SSIM loss. Small value helps structure/contours.')

    # Validation & logging
    parser.add_argument('--val_patch_based', action='store_true',
                        help='Use patch-based validation for memory efficiency')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Print loss every N iterations')
    parser.add_argument('--save_best_only', action='store_true',
                        help='Save only the best checkpoint based on validation')
    parser.add_argument('--early_stopping', type=int, default=0,
                        help='Early stopping patience (0 to disable)')

    # Resume training
    parser.add_argument('--resume', type=str, default='',
                        help='Path to checkpoint to resume from')

    # limit number of train images
    parser.add_argument('--max_train_images', type=int, default=None,
                        help='Use only first N image pairs for training (None = use all)')

    # save validation images
    parser.add_argument('--save_val_images', action='store_true',
                        help='Save some validation output images')
    parser.add_argument('--num_save_images', type=int, default=5,
                        help='How many validation images to save per validation run')

    # Layer 선택 (all / L / U)
    parser.add_argument('--layer', type=str, default='all',
                        help="Layer filter: all / L / U (case-insensitive).")
    
    # ==================== 개선된 Adapter 옵션 ====================
    parser.add_argument('--adapter_type', type=str, default='preserve',
                        choices=['basic', 'improved', 'preserve','multiscale', 'attention', 'hierarchical', 'dynamic'],
                        help='Adapter architecture type')
    parser.add_argument('--lambda_consistency', type=float, default=0.2,
                        help='Weight for consistency loss (base_out preservation)')
    parser.add_argument('--use_consistency_loss', action='store_true',
                        help='Enable consistency loss for better base model preservation')

    args, _ = parser.parse_known_args()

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


class EMA:
    """Exponential Moving Average for model weights"""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1 variant)"""
    def __init__(self, epsilon=1e-3):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred, target):
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.epsilon * self.epsilon)
        return torch.mean(loss)


class SSIMLoss(nn.Module):
    """SSIM Loss for structural similarity"""
    def __init__(self, window_size=11, size_average=True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self.create_window(window_size, self.channel)

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
                              for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, pred, target):
        if pred.size(1) != self.channel:
            self.channel = pred.size(1)
            self.window = self.create_window(self.window_size, self.channel)

        if pred.is_cuda and not self.window.is_cuda:
            self.window = self.window.to(pred.device)

        return 1 - self._ssim(pred, target, self.window, self.window_size,
                              self.channel, self.size_average)

    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)


# ==================== 추가: ConsistencyLoss ====================
class ConsistencyLoss(nn.Module):
    """
    Self-consistency loss: base_out과 final output 간의 일관성 유지
    - base model이 잘한 부분은 그대로 보존
    - base model이 못한 부분만 수정
    """
    def __init__(self, weight=0.2):
        super().__init__()
        self.weight = weight
    
    def forward(self, final_out, base_out, target):
        # base_out이 target에 가까우면 final_out도 base_out과 유사해야 함
        base_error = F.l1_loss(base_out, target, reduction='none')
        consistency_weight = torch.exp(-base_error)  # base가 좋은 곳은 weight 높게
        
        consistency_loss = (consistency_weight * F.l1_loss(final_out, base_out, reduction='none')).mean()
        
        return self.weight * consistency_loss


class DenoisePatchDataset(Dataset):
    """Dataset WITHOUT augmentation (only random patch cropping), enforced 1-channel
       + layer 옵션(L/U/all)으로 파일 필터링 (파일명에 'L' 또는 'U' 포함 여부)
    """
    def __init__(self,
                 clean_data_dir: str,
                 noise_data_dir: str,
                 patch_size: int,
                 patches_per_image: int,
                 max_images: Optional[int] = None,
                 layer: str = 'all'):
        super().__init__()
        self.clean_data_dir = clean_data_dir
        self.noise_data_dir = noise_data_dir
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.layer = layer
        self.to_tensor = transforms.ToTensor()

        # 1) 파일 리스트 수집
        clean_paths = sorted(glob.glob(os.path.join(self.clean_data_dir, '*')))
        noise_paths = sorted(glob.glob(os.path.join(self.noise_data_dir, '*')))

        # 2) layer 필터링
        if self.layer in ['L', 'U']:
            def _filter_by_layer(paths, layer_tag):
                filtered = []
                for p in paths:
                    name = os.path.basename(p)
                    if layer_tag in name:
                        filtered.append(p)
                return filtered

            clean_paths_layer = _filter_by_layer(clean_paths, self.layer)
            noise_paths_layer = _filter_by_layer(noise_paths, self.layer)

            if len(clean_paths_layer) == 0 or len(noise_paths_layer) == 0:
                print(f"[Warning] No images found for layer '{self.layer}'. Using all images.")
            else:
                clean_paths = clean_paths_layer
                noise_paths = noise_paths_layer
                print(f"Using only layer '{self.layer}' images: "
                      f"{len(clean_paths)} clean / {len(noise_paths)} noise")

        # 3) max_images로 개수 제한
        if max_images is not None:
            clean_paths = clean_paths[:max_images]
            noise_paths = noise_paths[:max_images]

        assert len(clean_paths) == len(noise_paths) and len(clean_paths) > 0

        self.clean = clean_paths
        self.noise = noise_paths

        print(f'B-domain: {len(self.clean)} images, '
              f'{self.patches_per_image} patches/image/epoch → '
              f'{len(self)} samples/epoch.')

    def __len__(self) -> int:
        return len(self.clean) * self.patches_per_image

    def _load_pair(self, img_idx: int):
        clean_path, noise_path = self.clean[img_idx], self.noise[img_idx]
        im_clean = Image.open(clean_path)
        im_noise = Image.open(noise_path)

        # 항상 그레이스케일로 강제
        im_clean = im_clean.convert('L')
        im_noise = im_noise.convert('L')

        clean_img = np.array(im_clean, dtype=np.float32)
        noise_img = np.array(im_noise, dtype=np.float32)
        return clean_img, noise_img

    def __getitem__(self, index: int):
        img_idx = index // self.patches_per_image
        clean_img, noise_img = self._load_pair(img_idx)

        h, w = clean_img.shape[:2]
        ps = self.patch_size
        assert h >= ps and w >= ps

        top = np.random.randint(0, h - ps + 1)
        left = np.random.randint(0, w - ps + 1)
        clean_patch = clean_img[top:top + ps, left:left + ps]
        noise_patch = noise_img[top:top + ps, left:left + ps]

        clean_tensor = self.to_tensor(clean_patch) / 255.0
        noise_tensor = self.to_tensor(noise_patch) / 255.0

        return clean_tensor, noise_tensor


def gradient(x: torch.Tensor):
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx, dy


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx, pred_dy = gradient(pred)
    tgt_dx, tgt_dy = gradient(target)
    return F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy)


def calculate_psnr(target: np.ndarray, ref: np.ndarray) -> float:
    img1 = target.astype(np.float32)
    img2 = ref.astype(np.float32)
    diff = img1 - img2
    mse = np.mean(np.square(diff))
    if mse == 0:
        return 99.0
    psnr = 10.0 * np.log10(255.0 * 255.0 / mse)
    return float(psnr)


def validation_denoise(clean_dataset_dir: str, noise_data_dir: str, layer: str = 'all'):
    """
    clean_dataset_dir, noise_data_dir 에서 전체 이미지를 읽어서
    (옵션) layer 문자('L' 또는 'U')가 파일 이름에 포함된 것만 필터링한 뒤
    clean/noise 이미지 배열과 경로 리스트를 리턴.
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
            print(f"[Warning] (validation) No images found for layer '{layer}'. Using all images.")
        else:
            clean_paths = clean_paths_layer
            noise_paths = noise_paths_layer
            print(f"[validation] Using only layer '{layer}' images: "
                  f"{len(clean_paths)} clean / {len(noise_paths)} noise")

    assert len(clean_paths) == len(noise_paths) and len(clean_paths) > 0

    images_clean, images_noise = [], []
    for fn1, fn2 in zip(clean_paths, noise_paths):
        im1, im2 = Image.open(fn1), Image.open(fn2)
        im1 = im1.convert('L')
        im2 = im2.convert('L')
        im1 = np.array(im1, dtype=np.float32)
        im2 = np.array(im2, dtype=np.float32)
        images_clean.append(im1)
        images_noise.append(im2)

    return images_clean, images_noise, clean_paths, noise_paths


def build_base_model(opt) -> nn.Module:
    if opt.arch == 'UNet':
        net = UNet(in_nc=opt.n_channel, out_nc=opt.n_channel, n_feature=opt.n_feature)
    elif opt.arch == 'RESNET':
        net = RESNET(in_nc=opt.n_channel, out_nc=opt.n_channel, n_feature=opt.n_feature)
    elif opt.arch == 'UNetImproved':
        net = ImprovedUNet(in_nc=opt.n_channel, out_nc=opt.n_channel, n_feature=opt.n_feature)
    else:
        raise ValueError(f'Unknown arch: {opt.arch}')
    return net


def load_base_weights(model: nn.Module, ckpt_path: str):
    state = torch.load(ckpt_path, map_location='cpu')
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    if any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f'[Warning] Missing keys: {missing}')
    if unexpected:
        print(f'[Warning] Unexpected keys: {unexpected}')
    print(f'Loaded base weights from {ckpt_path}')


def get_loss_function(loss_type: str):
    if loss_type == 'l1':
        return nn.L1Loss()
    elif loss_type == 'l2':
        return nn.MSELoss()
    elif loss_type == 'smooth_l1':
        return nn.SmoothL1Loss()
    elif loss_type == 'charbonnier':
        return CharbonnierLoss()
    else:
        raise ValueError(f'Unknown loss type: {loss_type}')


def save_checkpoint(model, optimizer, scheduler, epoch, opt, metrics=None, is_best=False):
    save_model_path = os.path.join(opt.save_model_path, opt.log_name)
    os.makedirs(save_model_path, exist_ok=True)

    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics or {},
    }

    if scheduler is not None:
        state['scheduler_state_dict'] = scheduler.state_dict()

    filename = 'best_model.pth' if is_best else f'epoch_adapter_{epoch:03d}.pth'
    save_path = os.path.join(save_model_path, filename)
    torch.save(state, save_path)
    print(f'Checkpoint saved to {save_path}')
    return save_path


def main():
    opt = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_devices
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Save config
    save_dir = os.path.join(opt.save_model_path, opt.log_name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(vars(opt), f, indent=2)

    # Validation image root
    val_img_root = os.path.join(save_dir, 'val_images')
    os.makedirs(val_img_root, exist_ok=True)

    # Dataset
    train_dataset = DenoisePatchDataset(
        opt.clean_data_dir,
        opt.noise_data_dir,
        opt.patch_size,
        opt.patches_per_image,
        max_images=opt.max_train_images,
        layer=opt.layer
    )
    train_loader = DataLoader(
        train_dataset, batch_size=opt.batchsize, shuffle=True,
        num_workers=opt.num_workers, pin_memory=True, drop_last=False
    )
    valid = validation_denoise(opt.clean_data_dir, opt.noise_data_dir, layer=opt.layer)

    # Model
    base_model = build_base_model(opt)
    load_base_weights(base_model, opt.pretrained_ckpt)
    base_model.to(device)

    # ==================== 개선: adapter_type 인자 추가 ====================
    model = DenoiserWithAdapter(
        base_model=base_model,
        in_channels=opt.n_channel,
        hidden_channels=opt.adapter_hidden,
        freeze_base=True,
        use_no_grad_for_base=True,
        adapter_type=opt.adapter_type  # ← 추가!
    )
    print(opt.adapter_type)
    if opt.parallel:
        model = nn.DataParallel(model)
    model = model.to(device)

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters (adapter only): {trainable_params:,}')

    # Optimizer & Scheduler
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=opt.lr
    )

    scheduler = None
    if opt.scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=opt.n_epoch)
    elif opt.scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # ==================== 개선: Loss functions 추가 ====================
    recon_criterion = get_loss_function(opt.loss_type)
    ssim_criterion = SSIMLoss() if opt.lambda_ssim > 0 else None
    consistency_criterion = ConsistencyLoss(weight=opt.lambda_consistency) if opt.use_consistency_loss else None

    # EMA
    ema = EMA(model, decay=opt.ema_decay) if opt.ema else None

    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if opt.mixed_precision else None

    # Resume
    start_epoch = 1
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f'Resumed from epoch {checkpoint["epoch"]}')

    # Training state
    best_psnr = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_psnr': [], 'lr': []}

    print('==> Enhanced training started')
    print(f'Adapter Type: {opt.adapter_type}, Hidden: {opt.adapter_hidden}')
    print(f'Mixed Precision: {opt.mixed_precision}, EMA: {opt.ema}')
    print(f'Scheduler: {opt.scheduler}, lambda_grad: {opt.lambda_grad}')
    print(f'lambda_ssim: {opt.lambda_ssim}, lambda_consistency: {opt.lambda_consistency}')
    print(f'Use Consistency Loss: {opt.use_consistency_loss}, Layer: {opt.layer}')

    for epoch in range(start_epoch, opt.n_epoch + 1):
        model.train()
        epoch_st = time.time()
        losses = []

        # LR warmup
        if opt.warmup_epochs > 0 and epoch <= opt.warmup_epochs:
            warmup_lr = opt.lr * epoch / opt.warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{opt.n_epoch}')
        for i, (clean, noisy) in enumerate(pbar, start=1):
            clean = clean.to(device)
            noisy = noisy.to(device)

            optimizer.zero_grad()

            # ==================== 개선: Consistency Loss 지원 ====================
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    # Consistency loss 사용 시 base_out도 함께 가져오기
                    if consistency_criterion is not None:
                        pred, base_out = model.module.forward_with_base(noisy) if opt.parallel else model.forward_with_base(noisy)
                    else:
                        pred = model(noisy)
                        base_out = None
                    
                    loss_recon = recon_criterion(pred, clean)
                    loss_grad = gradient_loss(pred, clean)
                    loss = loss_recon + opt.lambda_grad * loss_grad

                    if ssim_criterion is not None:
                        loss_ssim = ssim_criterion(pred, clean)
                        loss = loss + opt.lambda_ssim * loss_ssim
                    
                    # Consistency loss 추가
                    if consistency_criterion is not None and base_out is not None:
                        loss_cons = consistency_criterion(pred, base_out, clean)
                        loss = loss + loss_cons

                scaler.scale(loss).backward()

                if opt.gradient_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), opt.gradient_clip)

                scaler.step(optimizer)
                scaler.update()
            else:
                # Consistency loss 사용 시 base_out도 함께 가져오기
                if consistency_criterion is not None:
                    pred, base_out = model.module.forward_with_base(noisy) if opt.parallel else model.forward_with_base(noisy)
                else:
                    pred = model(noisy)
                    base_out = None
                
                loss_recon = recon_criterion(pred, clean)
                loss_grad = gradient_loss(pred, clean)
                loss = loss_recon + opt.lambda_grad * loss_grad

                if ssim_criterion is not None:
                    loss_ssim = ssim_criterion(pred, clean)
                    loss = loss + opt.lambda_ssim * loss_ssim
                
                # Consistency loss 추가
                if consistency_criterion is not None and base_out is not None:
                    loss_cons = consistency_criterion(pred, base_out, clean)
                    loss = loss + loss_cons

                loss.backward()

                if opt.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), opt.gradient_clip)

                optimizer.step()

            if ema is not None:
                ema.update()

            losses.append(loss_recon.item())
            pbar.set_postfix(
                loss=f'{loss_recon.item():.4f}',
                lr=f'{optimizer.param_groups[0]["lr"]:.6f}'
            )

        mean_loss = float(np.mean(losses))
        history['train_loss'].append(mean_loss)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        print(f'Epoch {epoch} done: loss={mean_loss:.6f}, time={time.time() - epoch_st:.2f}s')

        # Validation
        if epoch % opt.save_every == 0 or epoch == opt.n_epoch:
            if ema is not None:
                ema.apply_shadow()

            model.eval()
            val_psnrs = []

            with torch.no_grad():
                for i, (clean_np, noisy_np) in enumerate(zip(valid[0], valid[1])):
                    clean_uint8 = np.clip(clean_np, 0, 255).astype(np.uint8)
                    noisy_uint8 = np.clip(noisy_np, 0, 255).astype(np.uint8)

                    noisy_im = noisy_uint8.astype(np.float32) / 255.0
                    noisy_tensor = torch.from_numpy(noisy_im).unsqueeze(0).unsqueeze(0).to(device)

                    pred = model(noisy_tensor)
                    pred_gray = pred.squeeze(0).squeeze(0).cpu().numpy()

                    pred255 = np.clip(pred_gray * 255.0 + 0.5, 0, 255).astype(np.uint8)

                    psnr = calculate_psnr(pred255, clean_uint8)
                    val_psnrs.append(psnr)

                    # Save validation images
                    if opt.save_val_images and i < opt.num_save_images:
                        epoch_dir = os.path.join(val_img_root, f'epoch_{epoch:03d}')
                        os.makedirs(epoch_dir, exist_ok=True)

                        Image.fromarray(pred255, mode='L').save(
                            os.path.join(epoch_dir, f'pred_{i:03d}.png')
                        )
                        Image.fromarray(clean_uint8, mode='L').save(
                            os.path.join(epoch_dir, f'gt_{i:03d}.png')
                        )
                        Image.fromarray(noisy_uint8, mode='L').save(
                            os.path.join(epoch_dir, f'noisy_{i:03d}.png')
                        )

            mean_psnr = float(np.mean(val_psnrs))
            history['val_psnr'].append(mean_psnr)
            print(f'Validation PSNR: {mean_psnr:.2f} dB')

            is_best = mean_psnr > best_psnr
            if is_best:
                best_psnr = mean_psnr
                patience_counter = 0
                print(f'★ New best PSNR: {best_psnr:.2f} dB')
            else:
                patience_counter += 1

            if not opt.save_best_only or is_best:
                save_checkpoint(model, optimizer, scheduler, epoch, opt,
                                metrics={'psnr': mean_psnr, 'loss': mean_loss},
                                is_best=is_best)

            if ema is not None:
                ema.restore()

            if opt.early_stopping > 0 and patience_counter >= opt.early_stopping:
                print(f'Early stopping triggered after {patience_counter} epochs without improvement')
                break

        # Update scheduler
        if scheduler is not None:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(mean_loss)
            else:
                scheduler.step()

    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f'Training complete. Best PSNR: {best_psnr:.2f} dB')


if __name__ == '__main__':
    main()