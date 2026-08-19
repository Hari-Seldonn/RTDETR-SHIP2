"""Shared ResNet backbone and pyramid fusion for paired ship imagery.

The visible and infrared images are concatenated along the batch dimension before
the shared PResNet forward pass.  Therefore there is only one set of ResNet
parameters, while the two modality-specific P3/P4/P5 pyramids remain separate
until :class:`PyramidFusionShip` fuses corresponding levels.
"""

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

from src.core import register

from .common import ConvNormLayer
from .presnet import PResNet


__all__ = ["PResNetShip", "ChannelAttentionShip", "PyramidFusionShip"]


@register
class PResNetShip(nn.Module):
    """Run a single shared PResNet on an aligned visible/infrared image pair."""

    def __init__(
        self,
        depth=18,
        variant="d",
        num_stages=4,
        return_idx=(1, 2, 3),
        act="relu",
        freeze_at=-1,
        freeze_norm=False,
        pretrained=False,
    ):
        super().__init__()
        self.shared_backbone = PResNet(
            depth=depth,
            variant=variant,
            num_stages=num_stages,
            return_idx=list(return_idx),
            act=act,
            freeze_at=freeze_at,
            freeze_norm=freeze_norm,
            pretrained=pretrained,
        )
        self.out_channels = self.shared_backbone.out_channels
        self.out_strides = self.shared_backbone.out_strides

    def forward(
        self, visible: torch.Tensor, infrared: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        if visible.ndim != 4 or infrared.ndim != 4:
            raise ValueError(
                "PResNetShip expects visible and infrared tensors in [B, C, H, W] format."
            )
        if visible.shape[0] != infrared.shape[0] or visible.shape[2:] != infrared.shape[2:]:
            raise ValueError(
                "Visible and infrared batches must have identical batch/spatial dimensions, got "
                f"{tuple(visible.shape)} and {tuple(infrared.shape)}."
            )
        if visible.shape[1] != 3:
            raise ValueError(
                f"Visible input must have 3 channels, got {visible.shape[1]}."
            )
        if infrared.shape[1] != 1:
            raise ValueError(
                f"Infrared input must be a single-channel grayscale tensor, got "
                f"{infrared.shape[1]} channels."
            )

        batch_size = visible.shape[0]
        # PResNet's shared stem expects three channels. Expanding the grayscale
        # channel is parameter-free and keeps every ResNet weight shared.
        infrared_for_backbone = infrared.expand(-1, 3, -1, -1)
        shared_batch = torch.cat((visible, infrared_for_backbone), dim=0)
        shared_features = self.shared_backbone(shared_batch)

        visible_features = [feature[:batch_size] for feature in shared_features]
        infrared_features = [feature[batch_size:] for feature in shared_features]
        return visible_features, infrared_features


class ChannelAttentionShip(nn.Module):
    """CBAM-style channel attention for one concatenated pyramid level."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")

        hidden_channels = max(channels // reduction, 1)

        # 中文注释：平均池化和最大池化从两个角度提取全局通道描述。
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 中文注释：两个池化分支共享同一个MLP；先按reduction压缩通道，
        # 再恢复到Concat后的2C通道数。
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        # 中文注释：两种全局描述相加后经Sigmoid生成0~1通道权重。
        channel_weights = self.sigmoid(
            self.shared_mlp(self.avg_pool(feature))
            + self.shared_mlp(self.max_pool(feature))
        )
        # 中文注释：权重从[B, 2C, 1, 1]广播到全部空间位置进行逐通道加权。
        return feature * channel_weights


@register
class PyramidFusionShip(nn.Module):
    """Fuse each level with Concat -> Channel Attention -> Conv."""

    def __init__(
        self,
        in_channels: Sequence[int] = (128, 256, 512),
        kernel_size: int = 1,
        act: str = "silu",
        attention_reduction: int = 16,
    ):
        super().__init__()
        if not in_channels:
            raise ValueError("in_channels must contain at least one pyramid level.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if attention_reduction <= 0:
            raise ValueError("attention_reduction must be positive.")

        self.in_channels = list(in_channels)
        self.out_channels = list(in_channels)

        # 中文注释：P3、P4、P5分别配置一个互不共享参数的通道注意力模块。
        # ResNet18下三个注意力模块的输入通道分别为256、512、1024。
        self.channel_attentions = nn.ModuleList(
            [
                ChannelAttentionShip(
                    channels=channels * 2,
                    reduction=attention_reduction,
                )
                for channels in self.in_channels
            ]
        )
        # 中文注释：通道注意力之后，使用原来的1×1卷积将2C压缩回C。
        self.fusion_convs = nn.ModuleList(
            [
                ConvNormLayer(
                    ch_in=channels * 2,
                    ch_out=channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=kernel_size // 2,
                    act=act,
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
        for level, (visible, infrared, channels, attention, fusion_conv) in enumerate(
            zip(
                visible_features,
                infrared_features,
                self.in_channels,
                self.channel_attentions,
                self.fusion_convs,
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
            # 中文注释：同尺度的可见光与红外特征先沿通道维执行Concat。
            concatenated = torch.cat((visible, infrared), dim=1)

            # 中文注释：先做该尺度独立的通道加权，再进行Conv + BN + SiLU融合。
            attended = attention(concatenated)
            fused_features.append(fusion_conv(attended))

        return fused_features
