"""Dual-modality RT-DETR model for the paired ship dataset."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import register


__all__ = ["RTDETRShip"]


@register
class RTDETRShip(nn.Module):
    """Fuse visible/infrared backbone pyramids before the unchanged AIFI encoder."""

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
                "RTDETRShip expects samples=(visible_batch, infrared_batch)."
            )
        visible, infrared = samples
        if not torch.is_tensor(visible) or not torch.is_tensor(infrared):
            raise TypeError("Both RTDETRShip inputs must be torch tensors.")
        return visible, infrared

    def forward(self, samples, targets=None):
        visible, infrared = self._unpack_modalities(samples)

        if self.multi_scale and self.training:
            size = int(np.random.choice(self.multi_scale))
            visible = F.interpolate(visible, size=(size, size), mode="bilinear", align_corners=False)
            infrared = F.interpolate(infrared, size=(size, size), mode="bilinear", align_corners=False)

        visible_pyramid, infrared_pyramid = self.backbone(visible, infrared)
        fused_pyramid = self.fusion(visible_pyramid, infrared_pyramid)

        # HybridEncoder is intentionally unchanged. Its configured AIFI receives
        # the fused P5, and its original FPN/PAN path receives fused P3/P4/P5.
        encoded_features = self.encoder(fused_pyramid)
        return self.decoder(encoded_features, targets)

    def deploy(self):
        self.eval()
        for module in self.modules():
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self
