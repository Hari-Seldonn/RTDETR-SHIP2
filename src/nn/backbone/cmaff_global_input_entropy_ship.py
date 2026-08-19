"""CMAFF with sample-wise global entropy computed from model input images.

This is an isolated experimental variant.  The original channel-wise entropy
implementation in ``cmaff_ship.py`` is imported and reused for its unchanged
DEM/CSM layers, but that file is not modified by this variant.
"""

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from src.core import register

from .cmaff_ship import (
    CommonSelectiveCMAFFShip,
    DifferentialEnhanciveCMAFFShip,
)


__all__ = [
    "GlobalInputEntropyReliability",
    "CMAFFGlobalInputEntropyShip",
    "PyramidFusionCMAFFGlobalInputEntropyShip",
]


@register
class GlobalInputEntropyReliability(nn.Module):
    """Estimate one visible/IR reliability weight per input sample.

    RGB is first converted to a single luminance channel.  All spatial values
    of each sample are then flattened into one histogram, so the result is a
    sample-level weight rather than a channel-level weight.
    """

    def __init__(
        self,
        num_bins: int = 32,
        temperature: float = 0.25,
        eps: float = 1e-8,
        use_modality_calibration: bool = True,
        visible_entropy_median: float = 0.4663880616,
        visible_entropy_iqr: float = 0.2988914773,
        infrared_entropy_median: float = 0.7912458181,
        infrared_entropy_iqr: float = 0.5481389984,
    ):
        super().__init__()
        if num_bins < 2:
            raise ValueError("num_bins must be at least 2.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        calibration_values = (
            visible_entropy_median,
            visible_entropy_iqr,
            infrared_entropy_median,
            infrared_entropy_iqr,
        )
        if not all(math.isfinite(float(value)) for value in calibration_values):
            raise ValueError("Entropy calibration statistics must be finite.")
        if visible_entropy_iqr <= 0 or infrared_entropy_iqr <= 0:
            raise ValueError("Visible/infrared entropy IQR values must be positive.")

        self.num_bins = int(num_bins)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.use_modality_calibration = bool(use_modality_calibration)
        self.visible_entropy_median = float(visible_entropy_median)
        self.visible_entropy_iqr = float(visible_entropy_iqr)
        self.infrared_entropy_median = float(infrared_entropy_median)
        self.infrared_entropy_iqr = float(infrared_entropy_iqr)
        self._max_entropy = math.log2(self.num_bins)

    @staticmethod
    def rgb_to_luminance(visible: torch.Tensor) -> torch.Tensor:
        """Convert gamma-encoded RGB to one luminance/luma channel."""
        if visible.ndim != 4 or visible.shape[1] != 3:
            raise ValueError("Visible input must use [B, 3, H, W] format.")

        # 与旧实现不同：输入熵不再直接使用三通道 RGB，也不在特征通道上统计；
        # 先转为单通道亮度，使 RGB 与单通道 IR 都以 H*W 个标量建立 histogram。
        red = visible[:, 0:1]
        green = visible[:, 1:2]
        blue = visible[:, 2:3]
        return 0.299 * red + 0.587 * green + 0.114 * blue

    def _global_entropy(self, normalized: torch.Tensor) -> torch.Tensor:
        """Build one vectorized hard histogram per sample from [B, N]."""
        batch_size, num_values = normalized.shape
        bin_indices = torch.floor(normalized * self.num_bins).to(torch.long)
        bin_indices.clamp_(min=0, max=self.num_bins - 1)

        counts = torch.zeros(
            (batch_size, self.num_bins),
            device=normalized.device,
            dtype=torch.float32,
        )
        counts.scatter_add_(
            dim=1,
            index=bin_indices,
            src=torch.ones_like(bin_indices, dtype=torch.float32),
        )
        probabilities = counts / float(num_values)
        entropy = -(
            probabilities * torch.log2(probabilities + self.eps)
        ).sum(dim=1)
        return (entropy / self._max_entropy).clamp_(0.0, 1.0)

    def _reliability_weights(
        self,
        visible_entropy: torch.Tensor,
        infrared_entropy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert sample entropies into a normalized RGB/IR weight pair."""
        if visible_entropy.shape != infrared_entropy.shape:
            raise ValueError("Visible/infrared entropy tensors must have equal shapes.")

        if not self.use_modality_calibration:
            # 中文注释：保留旧版“绝对熵差 + sigmoid”仅用于严格消融实验。
            visible_weight = torch.sigmoid(
                (visible_entropy - infrared_entropy) / self.temperature
            )
            return visible_weight, 1.0 - visible_weight

        # 中文注释（相对旧版本的核心修改）：RGB和IR分别相对各自正常训练集
        # 的熵中位数计算偏差，再用各自IQR消除两种模态固有的熵尺度差异。
        visible_deviation = (
            visible_entropy - self.visible_entropy_median
        ) / (self.visible_entropy_iqr + self.eps)
        infrared_deviation = (
            infrared_entropy - self.infrared_entropy_median
        ) / (self.infrared_entropy_iqr + self.eps)

        # 中文注释：使用有符号标准化熵作为可靠性分数。相对各自训练基准
        # 熵越高，得分与权重越大；temperature控制两种模态权重分布的尖锐程度。
        weights = torch.softmax(
            torch.stack((visible_deviation, infrared_deviation), dim=1)
            / self.temperature,
            dim=1,
        )
        return weights[:, 0], weights[:, 1]

    @torch.no_grad()
    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if visible.ndim != 4 or infrared.ndim != 4:
            raise ValueError("Input images must use [B, C, H, W] format.")
        if visible.shape[1] != 3:
            raise ValueError(f"Visible input must have 3 channels, got {visible.shape[1]}.")
        if infrared.shape[1] != 1:
            raise ValueError(f"Infrared input must have 1 channel, got {infrared.shape[1]}.")
        if visible.shape[0] != infrared.shape[0] or visible.shape[2:] != infrared.shape[2:]:
            raise ValueError(
                "Visible and infrared inputs must have identical batch/spatial dimensions."
            )
        if visible.device != infrared.device:
            raise ValueError("Visible and infrared inputs must be on the same device.")
        if not visible.is_floating_point() or not infrared.is_floating_point():
            raise TypeError("Entropy inputs must be floating-point tensors.")
        if visible.shape[-2] == 0 or visible.shape[-1] == 0:
            raise ValueError("Entropy inputs must have non-empty spatial dimensions.")

        # 与旧实现不同：entropy 在共享 ResNet18 之前的模型输入图像上计算。
        # hard histogram 不可微，因此固定在 no_grad/float32 下执行以兼容 AMP。
        visible_stats = visible.detach().float()
        visible_luminance = self.rgb_to_luminance(visible_stats)
        infrared_stats = infrared.detach().float()
        batch_size = visible.shape[0]
        visible_flat = visible_luminance.reshape(batch_size, -1)
        infrared_flat = infrared_stats.reshape(batch_size, -1)

        # 与旧实现不同：不再为每个特征通道确定归一化范围，而是每个样本的
        # RGB 亮度图和 IR 图共同确定一个全局 min/max。
        common_min = torch.minimum(
            visible_flat.amin(dim=1, keepdim=True),
            infrared_flat.amin(dim=1, keepdim=True),
        )
        common_max = torch.maximum(
            visible_flat.amax(dim=1, keepdim=True),
            infrared_flat.amax(dim=1, keepdim=True),
        )
        common_range = common_max - common_min
        valid_range = common_range > self.eps
        safe_range = torch.where(
            valid_range,
            common_range,
            torch.ones_like(common_range),
        )

        visible_normalized = (visible_flat - common_min) / safe_range
        infrared_normalized = (infrared_flat - common_min) / safe_range
        visible_normalized = torch.where(
            valid_range,
            visible_normalized,
            torch.zeros_like(visible_normalized),
        ).clamp_(0.0, 1.0)
        infrared_normalized = torch.where(
            valid_range,
            infrared_normalized,
            torch.zeros_like(infrared_normalized),
        ).clamp_(0.0, 1.0)

        # 与旧实现不同：每个样本只获得一个 RGB entropy 和一个 IR entropy，
        # 输出形状为 [B]，而不是旧通道级方案的 [B, C]。
        visible_entropy = self._global_entropy(visible_normalized)
        infrared_entropy = self._global_entropy(infrared_normalized)

        visible_weight, infrared_weight = self._reliability_weights(
            visible_entropy,
            infrared_entropy,
        )

        # 与旧实现不同：权重 reshape 为 [B,1,1,1]，后续在三个尺度的全部
        # C/H/W 维度广播；同一样本的所有通道使用完全相同的模态权重。
        visible_weight = visible_weight.to(dtype=visible.dtype).reshape(
            batch_size, 1, 1, 1
        )
        infrared_weight = infrared_weight.to(dtype=visible.dtype).reshape(
            batch_size, 1, 1, 1
        )
        return visible_weight, infrared_weight, visible_entropy, infrared_entropy

    def extra_repr(self) -> str:
        return (
            f"num_bins={self.num_bins}, temperature={self.temperature}, "
            f"eps={self.eps}, use_modality_calibration="
            f"{self.use_modality_calibration}"
        )


class CMAFFGlobalInputEntropyShip(nn.Module):
    """One-scale original DEM+CSM CMAFF without post-CMAFF entropy weighting."""

    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        self.channels = int(channels)
        # 原 DEM/CSM 类、可学习层和注意力公式均直接复用，不增加卷积或 MLP。
        self.differential_enhancive = DifferentialEnhanciveCMAFFShip(channels)
        self.common_selective = CommonSelectiveCMAFFShip(channels, reduction)

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ) -> torch.Tensor:
        if visible.shape != infrared.shape:
            raise ValueError(
                "CMAFFGlobalInputEntropyShip requires equal feature shapes, got "
                f"{tuple(visible.shape)} and {tuple(infrared.shape)}."
            )
        if visible.ndim != 4 or visible.shape[1] != self.channels:
            raise ValueError(
                f"Expected [B, {self.channels}, H, W] features, got {tuple(visible.shape)}."
            )

        # 熵权重不作用于CMAFF输出。该模块保持原始DEM差异增强、CSM共同
        # 选择及两路结果相加，不根据输入熵执行任何特殊分支。
        return self.differential_enhancive(
            visible, infrared
        ) + self.common_selective(visible, infrared)


@register
class PyramidFusionCMAFFGlobalInputEntropyShip(nn.Module):
    """Pre-weight P3/P4/P5 modality features, then apply original CMAFF."""

    def __init__(
        self,
        in_channels: Sequence[int] = (128, 256, 512),
        reduction: int = 32,
    ):
        super().__init__()
        if not in_channels:
            raise ValueError("in_channels must contain at least one pyramid level.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")

        self.in_channels = list(in_channels)
        self.out_channels = list(in_channels)
        self.cmaff_blocks = nn.ModuleList(
            [
                CMAFFGlobalInputEntropyShip(channels, reduction)
                for channels in self.in_channels
            ]
        )

    @staticmethod
    def _validate_global_weight(
        weight: torch.Tensor,
        feature: torch.Tensor,
        name: str,
    ) -> torch.Tensor:
        expected = (feature.shape[0], 1, 1, 1)
        if tuple(weight.shape) != expected:
            raise ValueError(
                f"{name} must have shape {expected}, got {tuple(weight.shape)}."
            )
        return weight.to(device=feature.device, dtype=feature.dtype)

    def forward(
        self,
        visible_features: Sequence[torch.Tensor],
        infrared_features: Sequence[torch.Tensor],
        visible_weight: Optional[torch.Tensor] = None,
        infrared_weight: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        expected_levels = len(self.in_channels)
        if len(visible_features) != expected_levels or len(infrared_features) != expected_levels:
            raise ValueError(
                f"Expected {expected_levels} levels from each modality, got "
                f"{len(visible_features)} and {len(infrared_features)}."
            )
        if (visible_weight is None) != (infrared_weight is None):
            raise ValueError("Visible and infrared global weights must be provided together.")

        fused_features = []
        for level, (visible, infrared, channels, cmaff) in enumerate(
            zip(
                visible_features,
                infrared_features,
                self.in_channels,
                self.cmaff_blocks,
            ),
            start=3,
        ):
            if visible.shape != infrared.shape:
                raise ValueError(
                    f"P{level} visible/infrared shapes differ: "
                    f"{tuple(visible.shape)} vs {tuple(infrared.shape)}."
                )
            if visible.shape[1] != channels:
                raise ValueError(
                    f"P{level} has {visible.shape[1]} channels, expected {channels}."
                )

            # 信息熵权重仍然只作用于进入CMAFF之前的原始双模态特征。
            if visible_weight is not None:
                level_visible_weight = self._validate_global_weight(
                    visible_weight, visible, "visible_weight"
                )
                level_infrared_weight = self._validate_global_weight(
                    infrared_weight, infrared, "infrared_weight"
                )
                visible = visible * (2.0 * level_visible_weight)
                infrared = infrared * (2.0 * level_infrared_weight)

            # 加权后按原始CMAFF完整执行DEM、CSM与相加。
            fused_features.append(cmaff(visible, infrared))
        return fused_features
