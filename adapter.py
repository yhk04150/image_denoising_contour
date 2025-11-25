import torch
import torch.nn as nn


# class OutputAdapter(nn.Module):
#     """
#     Small residual CNN that refines the output of a frozen base denoiser.

#     Given noisy input y and base output x_base, it predicts a residual delta
#     and returns x_base + delta.
#     """
#     def __init__(self, in_channels: int = 1, hidden_channels: int = 16):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv2d(2 * in_channels, hidden_channels,
#                       kernel_size=3, padding=1, bias=True),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(hidden_channels, in_channels,
#                       kernel_size=3, padding=1, bias=True),
#         )

#     def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
#         # concat [noisy, base_out] along channel
#         x = torch.cat([noisy, base_out], dim=1)
#         delta = self.net(x)
#         return base_out + delta


# class DenoiserWithAdapter(nn.Module):
#     """
#     Wrapper that combines a frozen base denoiser and a small trainable adapter.
#     base_model: A-domain에서 학습된 UNet / RESNET / ImprovedUNet 등
#     """
#     def __init__(
#         self,
#         base_model: nn.Module,
#         in_channels: int = 1,
#         hidden_channels: int = 16,
#         freeze_base: bool = True,
#         use_no_grad_for_base: bool = True,
#     ):
#         super().__init__()
#         self.base = base_model
#         self.in_channels = in_channels
#         self.freeze_base = freeze_base
#         self.use_no_grad_for_base = use_no_grad_for_base

#         # base model freeze
#         if freeze_base:
#             for p in self.base.parameters():
#                 p.requires_grad = False

#         # very small CNN as adapter
#         self.adapter = OutputAdapter(
#             in_channels=in_channels,
#             hidden_channels=hidden_channels
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # base 출력은 gradient 필요 없으므로 no_grad로 래핑
#         if self.use_no_grad_for_base:
#             with torch.no_grad():
#                 base_out = self.base(x)
#         else:
#             base_out = self.base(x)
#         out = self.adapter(x, base_out)
#         return out


import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================================
# 개선된 Adapter 구조들
# ========================================

class OutputAdapter(nn.Module):
    """
    개선 1: Residual block with skip connection
    - 더 깊은 구조로 표현력 향상
    - Batch normalization 추가로 학습 안정화
    """
    def __init__(self, in_channels: int = 1, hidden_channels: int = 16):
        super().__init__()
        
        # Feature extraction from concatenated input
        self.conv1 = nn.Conv2d(2 * in_channels, hidden_channels, 
                               kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        
        # Residual block
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 
                               kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels, 
                               kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(hidden_channels)
        
        # Output projection
        self.conv_out = nn.Conv2d(hidden_channels, in_channels, 
                                  kernel_size=3, padding=1, bias=True)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        x = torch.cat([noisy, base_out], dim=1)
        
        # Initial feature extraction
        x = self.relu(self.bn1(self.conv1(x)))
        
        # Residual block
        identity = x
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = self.relu(x + identity)  # Skip connection
        
        # Predict residual
        delta = self.conv_out(x)
        
        return base_out + delta


class MultiScaleAdapter(nn.Module):
    """
    개선 2: Multi-scale feature fusion
    - 다양한 스케일에서 정보 추출
    - 디테일과 구조 정보 모두 활용
    """
    def __init__(self, in_channels: int = 1, hidden_channels: int = 16):
        super().__init__()
        
        # Multi-scale feature extraction
        self.scale1 = nn.Sequential(
            nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        self.scale2 = nn.Sequential(
            nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        
        self.scale3 = nn.Sequential(
            nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
        )
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * 3, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        x = torch.cat([noisy, base_out], dim=1)
        
        # Extract multi-scale features
        f1 = self.scale1(x)
        f2 = self.scale2(x)
        f3 = self.scale3(x)
        
        # Fuse and predict residual
        features = torch.cat([f1, f2, f3], dim=1)
        delta = self.fusion(features)
        
        return base_out + delta


class AttentionAdapter(nn.Module):
    """
    개선 3: Attention mechanism
    - base_out의 어떤 부분을 수정할지 attention으로 결정
    - 불필요한 영역은 그대로 유지
    """
    def __init__(self, in_channels: int = 1, hidden_channels: int = 16):
        super().__init__()
        
        # Feature extractor
        self.feature_net = nn.Sequential(
            nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Attention branch (어디를 수정할지)
        self.attention = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 2, 1, kernel_size=1),
            nn.Sigmoid(),  # 0~1 범위의 attention map
        )
        
        # Residual branch (얼마나 수정할지)
        self.residual = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        x = torch.cat([noisy, base_out], dim=1)
        
        # Extract features
        features = self.feature_net(x)
        
        # Compute attention map and residual
        attention_map = self.attention(features)  # [B, 1, H, W]
        delta = self.residual(features)           # [B, C, H, W]
        
        # Apply attention-weighted residual
        weighted_delta = attention_map * delta
        
        return base_out + weighted_delta


class HierarchicalAdapter(nn.Module):
    """
    개선 4: Hierarchical refinement
    - Coarse-to-fine 방식으로 점진적 개선
    - 저주파(구조) → 고주파(디테일) 순서로 수정
    """
    def __init__(self, in_channels: int = 1, hidden_channels: int = 16):
        super().__init__()
        
        # Coarse-level refinement (downsampled)
        self.coarse_net = nn.Sequential(
            nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
        )
        
        # Fine-level refinement (full resolution)
        self.fine_net = nn.Sequential(
            nn.Conv2d(2 * in_channels + hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        x = torch.cat([noisy, base_out], dim=1)
        
        # Coarse-level features
        coarse_features = self.coarse_net(x)
        
        # Fine-level refinement with coarse features
        fine_input = torch.cat([x, coarse_features], dim=1)
        delta = self.fine_net(fine_input)
        
        return base_out + delta


class DynamicAdapter(nn.Module):
    """
    개선 5: Dynamic convolution with content-aware weights
    - 입력 내용에 따라 convolution weights 동적 조정
    - 다양한 노이즈 패턴에 적응적 대응
    """
    def __init__(self, in_channels: int = 1, hidden_channels: int = 16, num_experts: int = 4):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_channels = hidden_channels
        
        # Global context (어떤 expert를 얼마나 사용할지 결정)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.router = nn.Sequential(
            nn.Linear(2 * in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, num_experts),
            nn.Softmax(dim=1),
        )
        
        # Multiple expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(2 * in_channels, hidden_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1),
            )
            for _ in range(num_experts)
        ])

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        B = noisy.size(0)
        x = torch.cat([noisy, base_out], dim=1)
        
        # Compute expert weights
        context = self.global_pool(x).view(B, -1)
        weights = self.router(context)  # [B, num_experts]
        
        # Weighted sum of expert outputs
        delta = 0
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)
            delta = delta + weights[:, i].view(B, 1, 1, 1) * expert_out
        
        return base_out + delta


# # ========================================
# # DenoiserWithAdapter 개선
# # ========================================

# class DenoiserWithAdapter(nn.Module):
#     """
#     개선된 Wrapper:
#     - adapter_type으로 다양한 adapter 선택 가능
#     - base_out을 중간 feature로 활용하는 옵션 추가
#     """
#     def __init__(
#         self,
#         base_model: nn.Module,
#         in_channels: int = 1,
#         hidden_channels: int = 16,
#         freeze_base: bool = True,
#         use_no_grad_for_base: bool = True,
#         adapter_type: str = 'attention',  # 'basic', 'multiscale', 'attention', 'hierarchical', 'dynamic'
#     ):
#         super().__init__()
#         self.base = base_model
#         self.in_channels = in_channels
#         self.freeze_base = freeze_base
#         self.use_no_grad_for_base = use_no_grad_for_base

#         if freeze_base:
#             for p in self.base.parameters():
#                 p.requires_grad = False

#         # Adapter 선택
#         adapter_dict = {
#             'basic': OutputAdapter,
#             'multiscale': MultiScaleAdapter,
#             'attention': AttentionAdapter,
#             'hierarchical': HierarchicalAdapter,
#             'dynamic': DynamicAdapter,
#         }
        
#         adapter_class = adapter_dict.get(adapter_type, AttentionAdapter)
#         self.adapter = adapter_class(
#             in_channels=in_channels,
#             hidden_channels=hidden_channels
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         if self.use_no_grad_for_base:
#             with torch.no_grad():
#                 base_out = self.base(x)
#         else:
#             base_out = self.base(x)
        
#         out = self.adapter(x, base_out)
#         return out

# ==================== StructurePreservingAdapter ====================
class StructurePreservingAdapter(nn.Module):
    def __init__(self, in_channels: int = 1, hidden_channels: int = 48):
        super().__init__()
        hc = hidden_channels
        
        self.diff_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, hc, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hc, hc, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        self.gate = nn.Sequential(
            nn.Conv2d(hc, hc // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hc // 4, in_channels, 1),
            nn.Sigmoid()
        )
        
        self.residual = nn.Sequential(
            nn.Conv2d(hc, hc, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hc, in_channels, 3, padding=1),
        )
        
        # 잔차 작게 초기화 (항등에 가깝게)
        for m in self.residual.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        x = torch.cat([noisy, base_out], dim=1)
        feat = self.diff_conv(x)
        gate = self.gate(feat)
        delta = self.residual(feat)
        return base_out + gate * delta


# ==================== 기타 어댑터들 (간략히) ====================
class OutputAdapter(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2*in_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1),
        )
    def forward(self, noisy, base_out):
        return base_out + self.net(torch.cat([noisy, base_out], 1))


# ==================== 핵심: DenoiserWithAdapter (forward_with_base 추가!) ====================
class DenoiserWithAdapter(nn.Module):
    def __init__(self, base_model, in_channels=1, hidden_channels=48,
                 freeze_base=True, use_no_grad_for_base=True, adapter_type='preserve'):
        super().__init__()
        self.base = base_model
        self.in_channels = in_channels
        self.use_no_grad_for_base = use_no_grad_for_base

        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

        # 어댑터 선택
        adapter_dict = {
            'basic': OutputAdapter,
            'preserve': StructurePreservingAdapter,
            # 다른 어댑터들도 필요하면 추가
        }
        adapter_cls = adapter_dict.get(adapter_type.lower(), StructurePreservingAdapter)
        self.adapter = adapter_cls(in_channels=in_channels, hidden_channels=hidden_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_no_grad_for_base:
            with torch.no_grad():
                base_out = self.base(x)
        else:
            base_out = self.base(x)
        return self.adapter(x, base_out)

    # 핵심 추가: consistency loss 쓸 때 base_out도 같이 반환
    def forward_with_base(self, x: torch.Tensor):

        if self.use_no_grad_for_base:
            with torch.no_grad():
                base_out = self.base(x)
        else:
            base_out = self.base(x)
        pred = self.adapter(x, base_out)
        return pred, base_out
# ========================================
# 개선된 Loss 설계
# ========================================

class AdaptiveLoss(nn.Module):
    """
    개선된 Loss 1: Adaptive weighting
    - Easy/Hard samples에 대해 다른 가중치 적용
    - Hard samples에 더 집중
    """
    def __init__(self, alpha=2.0):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, pred, target):
        # L1 loss
        diff = torch.abs(pred - target)
        
        # Adaptive weights: 큰 error에 더 집중
        weights = torch.pow(diff.detach(), self.alpha - 1)
        
        loss = (weights * diff).mean()
        return loss


class ConsistencyLoss(nn.Module):
    """
    개선된 Loss 2: Self-consistency loss
    - base_out과 final output 간의 일관성 유지
    - base model의 좋은 특성 보존
    """
    def __init__(self, weight=0.1):
        super().__init__()
        self.weight = weight
    
    def forward(self, final_out, base_out, target):
        # base_out이 target에 가까우면 final_out도 base_out과 유사해야 함
        base_error = F.l1_loss(base_out, target, reduction='none')
        consistency_weight = torch.exp(-base_error)  # base가 좋은 곳은 weight 높게
        
        consistency_loss = (consistency_weight * F.l1_loss(final_out, base_out, reduction='none')).mean()
        
        return self.weight * consistency_loss


class ProgressiveLoss(nn.Module):
    """
    개선된 Loss 3: Progressive loss
    - 학습 초기: base_out과 가깝게 유지 (안정성)
    - 학습 후기: target에 가깝게 수정 (성능)
    """
    def __init__(self, total_epochs=20):
        super().__init__()
        self.total_epochs = total_epochs
        self.current_epoch = 0
    
    def set_epoch(self, epoch):
        self.current_epoch = epoch
    
    def forward(self, pred, base_out, target):
        # Progressive weight: 0 → 1
        alpha = min(1.0, self.current_epoch / self.total_epochs)
        
        # Target loss (점점 증가)
        loss_target = F.l1_loss(pred, target)
        
        # Consistency loss (점점 감소)
        loss_consistency = F.l1_loss(pred, base_out)
        
        total_loss = alpha * loss_target + (1 - alpha) * loss_consistency
        
        return total_loss


class FeatureMatchingLoss(nn.Module):
    """
    개선된 Loss 4: Feature-level matching
    - base model의 intermediate features 활용
    - 단순 output뿐 아니라 feature space에서도 학습
    """
    def __init__(self, base_model, layer_names=['layer1', 'layer2'], weight=0.1):
        super().__init__()
        self.base_model = base_model
        self.layer_names = layer_names
        self.weight = weight
        self.features = {}
        
        # Hook to extract intermediate features
        def get_activation(name):
            def hook(model, input, output):
                self.features[name] = output.detach()
            return hook
        
        # Register hooks
        for name, module in base_model.named_modules():
            if name in layer_names:
                module.register_forward_hook(get_activation(name))
    
    def forward(self, pred, target):
        # Extract features from target
        with torch.no_grad():
            _ = self.base_model(target)
            target_features = self.features.copy()
        
        # Extract features from prediction
        _ = self.base_model(pred)
        pred_features = self.features.copy()
        
        # Feature matching loss
        loss = 0
        for name in self.layer_names:
            if name in target_features and name in pred_features:
                loss += F.mse_loss(pred_features[name], target_features[name])
        
        return self.weight * loss / len(self.layer_names)


class StructurePreservingAdapter(nn.Module):
    """
    GT 구조를 최대한 보존하면서 domain-specific artifact만 제거하는 adapter
    핵심 아이디어:
      1. Residual은 기본적으로 0에 가깝게 (Identity bias)
      2. Gate (0~1) 로 residual을 얼마나 적용할지 pixel-wise 제어
      3. Gate는 [noisy - base_out] 차이에만 반응 → 이미 깨끗한 영역은 gate ≈ 0
    """
    def __init__(self, in_channels: int = 1, hidden_channels: int = 32):
        super().__init__()
        
        # 1) Difference-aware feature extractor
        self.diff_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 2) Gate branch (0~1) → 얼마나 residual을 더할지
        self.gate = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels // 4, in_channels, 1),
            nn.Sigmoid()  # 핵심: 0에 가까운 게 기본
        )
        
        # 3) Residual branch (작게 초기화)
        self.residual = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1),
        )
        
        # Residual branch를 작게 초기화 (항등에 가깝게)
        for m in self.residual.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, noisy: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        x = torch.cat([noisy, base_out], dim=1)
        
        feat = self.diff_conv(x)
        
        gate = self.gate(feat)          # [B, C, H, W], 값이 0~1 (대부분 0에 가까움)
        delta = self.residual(feat)     # 작게 학습됨
        
        gated_delta = gate * delta      # 깨끗한 영역은 거의 0
        
        return base_out + gated_delta



class CombinedLoss(nn.Module):
    """
    통합 Loss: 여러 loss를 조합
    """
    def __init__(self, 
                 lambda_recon=1.0,
                 lambda_grad=0.3,
                 lambda_ssim=0.05,
                 lambda_consistency=0.1,
                 lambda_adaptive=0.0):
        super().__init__()
        
        self.lambda_recon = lambda_recon
        self.lambda_grad = lambda_grad
        self.lambda_ssim = lambda_ssim
        self.lambda_consistency = lambda_consistency
        self.lambda_adaptive = lambda_adaptive
        
        # Individual losses
        self.recon_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss() if lambda_ssim > 0 else None
        self.consistency_loss = ConsistencyLoss(weight=lambda_consistency) if lambda_consistency > 0 else None
        self.adaptive_loss = AdaptiveLoss() if lambda_adaptive > 0 else None
    
    def gradient_loss(self, pred, target):
        """Edge preservation loss"""
        def gradient(x):
            dx = x[:, :, :, 1:] - x[:, :, :, :-1]
            dy = x[:, :, 1:, :] - x[:, :, :-1, :]
            return dx, dy
        
        pred_dx, pred_dy = gradient(pred)
        tgt_dx, tgt_dy = gradient(target)
        
        return F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy)
    
    def forward(self, pred, target, base_out=None):
        loss = 0
        loss_dict = {}
        
        # Reconstruction loss
        if self.lambda_recon > 0:
            loss_recon = self.recon_loss(pred, target)
            loss += self.lambda_recon * loss_recon
            loss_dict['recon'] = loss_recon.item()
        
        # Gradient loss
        if self.lambda_grad > 0:
            loss_grad = self.gradient_loss(pred, target)
            loss += self.lambda_grad * loss_grad
            loss_dict['grad'] = loss_grad.item()
        
        # SSIM loss
        if self.ssim_loss is not None and self.lambda_ssim > 0:
            loss_ssim = self.ssim_loss(pred, target)
            loss += self.lambda_ssim * loss_ssim
            loss_dict['ssim'] = loss_ssim.item()
        
        # Consistency loss (base_out 필요)
        if self.consistency_loss is not None and base_out is not None and self.lambda_consistency > 0:
            loss_cons = self.consistency_loss(pred, base_out, target)
            loss += loss_cons
            loss_dict['consistency'] = loss_cons.item()
        
        # Adaptive loss
        if self.adaptive_loss is not None and self.lambda_adaptive > 0:
            loss_adapt = self.adaptive_loss(pred, target)
            loss += self.lambda_adaptive * loss_adapt
            loss_dict['adaptive'] = loss_adapt.item()
        
        loss_dict['total'] = loss.item()
        
        return loss, loss_dict


class SSIMLoss(nn.Module):
    """SSIM Loss (기존 코드 재사용)"""
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size
    
    def forward(self, pred, target):
        # Simplified SSIM implementation
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        mu_x = F.avg_pool2d(pred, self.window_size, stride=1, padding=self.window_size // 2)
        mu_y = F.avg_pool2d(target, self.window_size, stride=1, padding=self.window_size // 2)
        
        sigma_x = F.avg_pool2d(pred ** 2, self.window_size, stride=1, padding=self.window_size // 2) - mu_x ** 2
        sigma_y = F.avg_pool2d(target ** 2, self.window_size, stride=1, padding=self.window_size // 2) - mu_y ** 2
        sigma_xy = F.avg_pool2d(pred * target, self.window_size, stride=1, padding=self.window_size // 2) - mu_x * mu_y
        
        ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
        
        return 1 - ssim_map.mean()


# ========================================
# 사용 예시
# ========================================

if __name__ == '__main__':
    # Adapter 비교 테스트
    in_channels = 1
    hidden_channels = 16
    
    # Dummy base model
    class DummyBase(nn.Module):
        def forward(self, x):
            return x * 0.9  # Simple dummy operation
    
    base_model = DummyBase()
    
    # Test different adapters
    adapters = {
        'basic': OutputAdapter(in_channels, hidden_channels),
        'multiscale': MultiScaleAdapter(in_channels, hidden_channels),
        'attention': AttentionAdapter(in_channels, hidden_channels),
        'hierarchical': HierarchicalAdapter(in_channels, hidden_channels),
        'dynamic': DynamicAdapter(in_channels, hidden_channels, num_experts=4),
        'preserve': StructurePreservingAdapter(in_channels, hidden_channels),
    }
    
    noisy = torch.randn(2, 1, 64, 64)
    base_out = torch.randn(2, 1, 64, 64)
    
    print("Adapter Parameter Count:")
    for name, adapter in adapters.items():
        params = sum(p.numel() for p in adapter.parameters())
        output = adapter(noisy, base_out)
        print(f"{name:15s}: {params:,} params, output shape: {output.shape}")
    
    # Loss 테스트
    print("\n" + "="*50)
    print("Loss Function Test:")
    
    pred = torch.randn(2, 1, 64, 64)
    target = torch.randn(2, 1, 64, 64)
    
    combined_loss = CombinedLoss(
        lambda_recon=1.0,
        lambda_grad=0.3,
        lambda_ssim=0.05,
        lambda_consistency=0.1,
    )
    
    loss, loss_dict = combined_loss(pred, target, base_out=base_out)
    print(f"Total Loss: {loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"  {k}: {v:.4f}")