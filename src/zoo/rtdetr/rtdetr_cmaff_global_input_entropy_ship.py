"""RT-DETR ship variant using sample-level entropy from input RGB/IR images."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core import register


__all__ = ["RTDETRCMAFFGlobalInputEntropyShip"]


@register
class RTDETRCMAFFGlobalInputEntropyShip(nn.Module):
    """Shared-backbone RT-DETR with global input-image entropy reliability."""

    __inject__ = ["backbone", "fusion", "input_reliability", "encoder", "decoder"]

    def __init__(
        self,
        backbone,
        fusion,
        input_reliability,
        encoder,
        decoder,
        multi_scale=None,
        use_input_entropy_reliability=True,
        entropy_debug=False,
    ):
        super().__init__()
        self.backbone = backbone
        self.fusion = fusion
        self.input_reliability = input_reliability
        self.encoder = encoder
        self.decoder = decoder
        self.multi_scale = multi_scale
        self.use_input_entropy_reliability = bool(use_input_entropy_reliability)
        self.entropy_debug = bool(entropy_debug)
        self.last_input_entropy_debug = None

    @staticmethod
    def _unpack_modalities(samples) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(samples, (tuple, list)) or len(samples) != 2:
            raise TypeError(
                "RTDETRCMAFFGlobalInputEntropyShip expects "
                "samples=(visible_batch, infrared_batch)."
            )
        visible, infrared = samples
        if not torch.is_tensor(visible) or not torch.is_tensor(infrared):
            raise TypeError("Both model inputs must be torch tensors.")
        return visible, infrared

    def forward(self, samples, targets=None):
        visible, infrared = self._unpack_modalities(samples)

        if self.use_input_entropy_reliability:
            # 与旧实现不同：在共享 ResNet18 和模型内 multi-scale resize 之前，
            # 直接从模型收到的 RGB/IR 输入图像计算一次全局 entropy 权重。
            (
                visible_weight,
                infrared_weight,
                visible_entropy,
                infrared_entropy,
            ) = self.input_reliability(visible, infrared)
            if self.entropy_debug:
                self.last_input_entropy_debug = {
                    "visible_weight": visible_weight,
                    "infrared_weight": infrared_weight,
                    "visible_entropy": visible_entropy,
                    "infrared_entropy": infrared_entropy,
                }
            else:
                self.last_input_entropy_debug = None
        else:
            visible_weight = None
            infrared_weight = None
            self.last_input_entropy_debug = None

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

        # 共享 ResNet18、P3/P4/P5 位置、HybridEncoder/AIFI 和 decoder 均不变。
        visible_pyramid, infrared_pyramid = self.backbone(visible, infrared)
        fused_pyramid = self.fusion(
            visible_pyramid,
            infrared_pyramid,
            visible_weight=visible_weight,
            infrared_weight=infrared_weight,
        )
        encoded_features = self.encoder(fused_pyramid)
        return self.decoder(encoded_features, targets)

    def deploy(self):
        self.eval()
        for module in self.modules():
            if hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self
