"""RT-DETR-Ship variant whose P3/P4/P5 pairs are fused by CMAFF."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import register


__all__ = ["RTDETRCMAFFShip"]


@register
class RTDETRCMAFFShip(nn.Module):
    """Shared-backbone dual-modality RT-DETR with three CMAFF fusion blocks."""

    __inject__ = ["backbone", "fusion", "encoder", "decoder"]

    def __init__(self, backbone, fusion, encoder, decoder, multi_scale=None):
        super().__init__()
        self.backbone = backbone
        self.fusion = fusion
        self.encoder = encoder
        self.decoder = decoder
        self.multi_scale = multi_scale

    @staticmethod
    def _unpack_modalities(samples) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(samples, (tuple, list)) or len(samples) != 2:
            raise TypeError(
                "RTDETRCMAFFShip expects samples=(visible_batch, infrared_batch)."
            )
        visible, infrared = samples
        if not torch.is_tensor(visible) or not torch.is_tensor(infrared):
            raise TypeError("Both RTDETRCMAFFShip inputs must be torch tensors.")
        return visible, infrared

    def forward(self, samples, targets=None):
        visible, infrared = self._unpack_modalities(samples)

        if self.multi_scale and self.training:
            size = int(np.random.choice(self.multi_scale))
            visible = F.interpolate(
                visible,
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )
            infrared = F.interpolate(
                infrared,
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )

        visible_pyramid, infrared_pyramid = self.backbone(visible, infrared)
        fused_pyramid = self.fusion(visible_pyramid, infrared_pyramid)

        # 中文注释：这里只替换 P3/P4/P5 融合方式；HybridEncoder、AIFI 和解码器保持原结构。
        encoded_features = self.encoder(fused_pyramid)
        return self.decoder(encoded_features, targets)

    def deploy(self):
        self.eval()
        for module in self.modules():
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self
