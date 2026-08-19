"""CMAFF pyramid fusion adapted for paired visible/infrared ship features.

The implementation follows equations (3)-(16) in:
"Cross-Modality Attentive Feature Fusion for Object Detection in
Multispectral Remote Sensing Imagery".

The optional entropy branch is deliberately parameter-free.  It estimates
sample-wise, channel-wise modality reliability, but it never changes the raw
features used by the original DEM and CSM branches.
"""

import math
from typing import List, Sequence

import torch
import torch.nn as nn

from src.core import register


__all__ = [
    "DifferentialEnhanciveCMAFFShip",
    "CommonSelectiveCMAFFShip",
    "ChannelEntropyReliability",
    "CMAFFShip",
    "PyramidFusionCMAFFShip",
]


class DifferentialEnhanciveCMAFFShip(nn.Module):
    """Use the signed visible-infrared difference to enhance both modalities."""

    def __init__(self, channels: int):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")

        self.channels = channels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 中文注释：论文公式(7)(8)中的 F_SC。平均池化和最大池化共享同一个 C→C 映射。
        self.shared_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=1,
            bias=True,
        )
        self.sigmoid = nn.Sigmoid()

    def channel_attention(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ) -> torch.Tensor:
        """Return the original DEM channel attention ``M_DM``."""
        # DEM models cross-modality differences from the unweighted raw
        # visible/infrared features.  Keep the signed difference from the
        # original CMAFF implementation.
        differential = visible - infrared
        return self.sigmoid(
            self.shared_conv(self.avg_pool(differential))
            + self.shared_conv(self.max_pool(differential))
        )

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ) -> torch.Tensor:
        # 中文注释：严格采用论文公式(4)的有符号差值，而不是绝对值。
        differential = visible - infrared

        # 中文注释：对应公式(6)-(10)，由差异特征的 GAP/GMP 生成通道增强权重 M_DM。
        differential_attention = self.sigmoid(
            self.shared_conv(self.avg_pool(differential))
            + self.shared_conv(self.max_pool(differential))
        )

        # 中文注释：对应公式(5)。残差项 1 保留两个模态的原始特征。
        return (
            visible * (1.0 + differential_attention)
            + infrared * (1.0 + differential_attention)
        )


class CommonSelectiveCMAFFShip(nn.Module):
    """Select visible/infrared channels using their common feature context."""

    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")

        self.channels = channels
        self.reduction = reduction
        hidden_channels = max(channels // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # 中文注释：论文说明两条两层 FC 分支共享第一层，并压缩到输入通道的 1/32。
        self.shared_reduce = nn.Conv2d(
            channels,
            hidden_channels,
            kernel_size=1,
            bias=True,
        )
        self.activation = nn.ReLU(inplace=True)

        # 中文注释：共享降维后分别生成可见光和红外的 C 维通道 logits。
        self.visible_expand = nn.Conv2d(
            hidden_channels,
            channels,
            kernel_size=1,
            bias=True,
        )
        self.infrared_expand = nn.Conv2d(
            hidden_channels,
            channels,
            kernel_size=1,
            bias=True,
        )

    def modality_attention(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ):
        """Return the original CSM modality attentions ``M_CM_R/M_CM_T``."""
        # CSM selects useful common-modality channels from the unweighted raw
        # feature sum.  Softmax is performed only over the two modalities.
        common = visible + infrared
        descriptor = self.avg_pool(common)
        hidden = self.activation(self.shared_reduce(descriptor))

        visible_logits = self.visible_expand(hidden)
        infrared_logits = self.infrared_expand(hidden)
        modality_logits = torch.stack(
            (visible_logits, infrared_logits),
            dim=1,
        )
        modality_weights = torch.softmax(modality_logits, dim=1)
        return modality_weights[:, 0], modality_weights[:, 1]

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ) -> torch.Tensor:
        # 中文注释：对应公式(3)(15)，先从两模态求和特征中获得共有模态描述。
        common = visible + infrared
        descriptor = self.avg_pool(common)
        hidden = self.activation(self.shared_reduce(descriptor))

        visible_logits = self.visible_expand(hidden)
        infrared_logits = self.infrared_expand(hidden)

        # 中文注释：对应公式(12)，在“模态维”做 Softmax；每个通道的两模态权重之和为 1。
        modality_logits = torch.stack(
            (visible_logits, infrared_logits),
            dim=1,
        )
        modality_weights = torch.softmax(modality_logits, dim=1)
        visible_weight = modality_weights[:, 0]
        infrared_weight = modality_weights[:, 1]

        # 中文注释：对应公式(11)，选择后的两模态特征直接相加为 F_CM。
        return visible * visible_weight + infrared * infrared_weight


class ChannelEntropyReliability(nn.Module):
    """Parameter-free channel-wise entropy reliability for two modalities.

    For every ``[batch, channel]`` pair, visible and infrared values share one
    min/max range.  A vectorized hard histogram is then built independently for
    each modality.  The histogram operation is intentionally non-differentiable
    and runs under ``torch.no_grad()`` in float32 for AMP stability.
    """

    def __init__(
        self,
        num_bins: int = 32,
        temperature: float = 0.25,
        eps: float = 1e-8,
    ):
        super().__init__()
        if num_bins < 2:
            raise ValueError("num_bins must be at least 2.")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if eps <= 0:
            raise ValueError("eps must be positive.")

        self.num_bins = int(num_bins)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self._max_entropy = math.log2(self.num_bins)

    def _normalized_entropy(
        self,
        feature: torch.Tensor,
        common_min: torch.Tensor,
        safe_range: torch.Tensor,
        valid_range: torch.Tensor,
    ) -> torch.Tensor:
        """Build ``B*C`` independent histograms without Python B/C loops."""
        batch_size, channels, height, width = feature.shape
        spatial_size = height * width

        normalized = (feature - common_min) / safe_range
        normalized = torch.where(valid_range, normalized, torch.zeros_like(normalized))
        normalized = normalized.clamp_(0.0, 1.0)

        # The right edge 1.0 belongs to the last bin.  scatter_add_ creates one
        # histogram per flattened [sample, channel] row.
        bin_indices = torch.floor(normalized * self.num_bins).to(torch.long)
        bin_indices.clamp_(min=0, max=self.num_bins - 1)
        bin_indices = bin_indices.reshape(batch_size * channels, spatial_size)

        counts = torch.zeros(
            (batch_size * channels, self.num_bins),
            device=feature.device,
            dtype=torch.float32,
        )
        counts.scatter_add_(
            dim=1,
            index=bin_indices,
            src=torch.ones_like(bin_indices, dtype=torch.float32),
        )
        probabilities = counts / float(spatial_size)
        entropy = -(
            probabilities * torch.log2(probabilities + self.eps)
        ).sum(dim=1)
        normalized_entropy = (entropy / self._max_entropy).clamp_(0.0, 1.0)
        return normalized_entropy.reshape(batch_size, channels)

    @torch.no_grad()
    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
    ):
        if visible.shape != infrared.shape:
            raise ValueError(
                "ChannelEntropyReliability requires equal visible/infrared shapes, got "
                f"{tuple(visible.shape)} and {tuple(infrared.shape)}."
            )
        if visible.ndim != 4:
            raise ValueError(
                "ChannelEntropyReliability expects [B, C, H, W] feature tensors."
            )
        if visible.device != infrared.device:
            raise ValueError("Visible and infrared features must be on the same device.")
        if not visible.is_floating_point() or not infrared.is_floating_point():
            raise TypeError("Entropy inputs must be floating-point tensors.")
        if visible.shape[-2] == 0 or visible.shape[-1] == 0:
            raise ValueError("Entropy inputs must have non-empty spatial dimensions.")

        # Histogram statistics use detached float32 values.  This avoids an
        # unnecessary graph and makes fp16/bfloat16 entropy numerically stable.
        visible_stats = visible.detach().to(dtype=torch.float32)
        infrared_stats = infrared.detach().to(dtype=torch.float32)

        visible_min = visible_stats.amin(dim=(-2, -1), keepdim=True)
        infrared_min = infrared_stats.amin(dim=(-2, -1), keepdim=True)
        visible_max = visible_stats.amax(dim=(-2, -1), keepdim=True)
        infrared_max = infrared_stats.amax(dim=(-2, -1), keepdim=True)

        common_min = torch.minimum(visible_min, infrared_min)
        common_max = torch.maximum(visible_max, infrared_max)
        common_range = common_max - common_min
        valid_range = common_range > self.eps
        # Constant/nearly constant paired channels are mapped to zero rather
        # than divided by a tiny value; both entropies then safely become zero.
        safe_range = torch.where(
            valid_range,
            common_range,
            torch.ones_like(common_range),
        )

        visible_entropy = self._normalized_entropy(
            visible_stats, common_min, safe_range, valid_range
        )
        infrared_entropy = self._normalized_entropy(
            infrared_stats, common_min, safe_range, valid_range
        )

        delta_entropy = visible_entropy - infrared_entropy
        visible_weight = torch.sigmoid(delta_entropy / self.temperature)
        infrared_weight = 1.0 - visible_weight

        batch_size, channels = visible_entropy.shape
        # Match feature dtype so AMP fusion remains in fp16/bfloat16.  Entropy
        # values stay float32 for reliable diagnostics.
        visible_weight = visible_weight.to(dtype=visible.dtype).reshape(
            batch_size, channels, 1, 1
        )
        infrared_weight = infrared_weight.to(dtype=visible.dtype).reshape(
            batch_size, channels, 1, 1
        )
        return visible_weight, infrared_weight, visible_entropy, infrared_entropy

    def extra_repr(self) -> str:
        return (
            f"num_bins={self.num_bins}, temperature={self.temperature}, "
            f"eps={self.eps}"
        )


class CMAFFShip(nn.Module):
    """Parallel CMAFF block for one same-resolution modality feature pair."""

    def __init__(
        self,
        channels: int,
        reduction: int = 32,
        use_entropy_reliability: bool = False,
        entropy_num_bins: int = 32,
        entropy_temperature: float = 0.25,
        entropy_eps: float = 1e-8,
    ):
        super().__init__()
        self.channels = channels
        self.use_entropy_reliability = bool(use_entropy_reliability)
        self.differential_enhancive = DifferentialEnhanciveCMAFFShip(channels)
        self.common_selective = CommonSelectiveCMAFFShip(channels, reduction)
        self.entropy_reliability = (
            ChannelEntropyReliability(
                num_bins=entropy_num_bins,
                temperature=entropy_temperature,
                eps=entropy_eps,
            )
            if self.use_entropy_reliability
            else None
        )

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
        return_debug: bool = False,
    ):
        if visible.shape != infrared.shape:
            raise ValueError(
                "CMAFFShip requires equal visible/infrared shapes, got "
                f"{tuple(visible.shape)} and {tuple(infrared.shape)}."
            )
        if visible.ndim != 4:
            raise ValueError("CMAFFShip expects [B, C, H, W] feature tensors.")
        if visible.shape[1] != self.channels:
            raise ValueError(
                f"CMAFFShip received {visible.shape[1]} channels, "
                f"expected {self.channels}."
            )

        if not self.use_entropy_reliability:
            # Disabled mode executes the original DEM + CSM + Add path exactly.
            differential_feature = self.differential_enhancive(visible, infrared)
            common_feature = self.common_selective(visible, infrared)
            fused_feature = differential_feature + common_feature
            if return_debug:
                neutral_weight = torch.full(
                    (visible.shape[0], visible.shape[1], 1, 1),
                    0.5,
                    device=visible.device,
                    dtype=visible.dtype,
                )
                return fused_feature, neutral_weight, neutral_weight, None, None
            return fused_feature

        # DEM: model and enhance modality-difference channels from raw F_R/F_T.
        differential_attention = self.differential_enhancive.channel_attention(
            visible, infrared
        )
        # CSM: select useful common-modality channels from raw F_R/F_T.
        visible_common_attention, infrared_common_attention = (
            self.common_selective.modality_attention(visible, infrared)
        )

        visible_refined = visible * (
            1.0 + differential_attention + visible_common_attention
        )
        infrared_refined = infrared * (
            1.0 + differential_attention + infrared_common_attention
        )

        # Entropy reliability is a parallel, parameter-free estimator.  Its
        # weights act only after DEM/CSM refinement; raw branch definitions are
        # therefore unchanged.
        (
            visible_weight,
            infrared_weight,
            visible_entropy,
            infrared_entropy,
        ) = self.entropy_reliability(visible, infrared)

        # Factor 2 preserves the original two-stream additive feature scale.
        # W_R == W_T == 0.5 exactly reduces to F_refine_R + F_refine_T.
        fused_feature = 2.0 * (
            visible_weight * visible_refined
            + infrared_weight * infrared_refined
        )

        if return_debug:
            return (
                fused_feature,
                visible_weight,
                infrared_weight,
                visible_entropy,
                infrared_entropy,
            )
        return fused_feature


@register
class PyramidFusionCMAFFShip(nn.Module):
    """Apply three independent CMAFF blocks to the P3/P4/P5 modality pairs."""

    def __init__(
        self,
        in_channels: Sequence[int] = (128, 256, 512),
        reduction: int = 32,
        use_entropy_reliability: bool = False,
        entropy_num_bins: int = 32,
        entropy_temperature: float = 0.25,
        entropy_eps: float = 1e-8,
        entropy_debug: bool = False,
    ):
        super().__init__()
        if not in_channels:
            raise ValueError("in_channels must contain at least one pyramid level.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")

        self.in_channels = list(in_channels)
        self.out_channels = list(in_channels)
        self.entropy_debug = bool(entropy_debug)
        self.last_entropy_debug = None

        # 中文注释：P3、P4、P5 分别使用独立参数的 CMAFF，不跨尺度共享注意力参数。
        self.cmaff_blocks = nn.ModuleList(
            [
                CMAFFShip(
                    channels=channels,
                    reduction=reduction,
                    use_entropy_reliability=use_entropy_reliability,
                    entropy_num_bins=entropy_num_bins,
                    entropy_temperature=entropy_temperature,
                    entropy_eps=entropy_eps,
                )
                for channels in self.in_channels
            ]
        )

    def forward(
        self,
        visible_features: Sequence[torch.Tensor],
        infrared_features: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        expected_levels = len(self.in_channels)
        if len(visible_features) != expected_levels or len(infrared_features) != expected_levels:
            raise ValueError(
                f"Expected {expected_levels} levels from each modality, got "
                f"{len(visible_features)} and {len(infrared_features)}."
            )

        fused_features = []
        entropy_debug_records = [] if self.entropy_debug else None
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
            if self.entropy_debug:
                (
                    fused,
                    visible_weight,
                    infrared_weight,
                    visible_entropy,
                    infrared_entropy,
                ) = cmaff(visible, infrared, return_debug=True)
                entropy_debug_records.append(
                    {
                        "level": f"P{level}",
                        "visible_weight": visible_weight,
                        "infrared_weight": infrared_weight,
                        "visible_entropy": visible_entropy,
                        "infrared_entropy": infrared_entropy,
                    }
                )
                fused_features.append(fused)
            else:
                fused_features.append(cmaff(visible, infrared))

        # Keep the network output as List[Tensor].  Debug statistics are exposed
        # out-of-band so HybridEncoder/AIFI connections remain unchanged.
        self.last_entropy_debug = entropy_debug_records
        return fused_features
