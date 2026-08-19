"""Training/evaluation modality dropout for paired visible/infrared ship images."""

import secrets
from typing import Dict, Optional, Sequence, Tuple

import torch


__all__ = ["EvalModalDropoutShip", "TrainModalDropoutShip"]


class EvalModalDropoutShip:
    """Randomly zero one input modality for a configurable fraction of samples."""

    _MODE_ALIASES = {
        "none": "none",
        "visible": "visible",
        "rgb": "visible",
        "infrared": "infrared",
        "ir": "infrared",
        "random": "random",
    }

    def __init__(self, config: Optional[Dict] = None, rank: int = 0):
        config = {} if config is None else dict(config)

        raw_mode = str(config.get("modality", "infrared")).lower()
        if raw_mode not in self._MODE_ALIASES:
            choices = ", ".join(sorted(self._MODE_ALIASES))
            raise ValueError(
                f"Unsupported eval modality-dropout mode '{raw_mode}'. "
                f"Expected one of: {choices}."
            )

        self.mode = self._MODE_ALIASES[raw_mode]
        self.ratio = float(config.get("ratio", 0.0))
        if not 0.0 <= self.ratio <= 1.0:
            raise ValueError(
                f"eval_modal_dropout.ratio must be in [0, 1], got {self.ratio}."
            )

        requested = bool(config.get("enabled", False))
        self.enabled = requested and self.mode != "none" and self.ratio > 0.0

        configured_seed = config.get("seed", None)
        if configured_seed is None:
            # 中文注释：默认每次创建评估器都使用新种子，避免多次评估固定缺失同一批样本。
            base_seed = secrets.randbits(63)
        else:
            base_seed = int(configured_seed)
            if base_seed < 0:
                raise ValueError("eval_modal_dropout.seed must be non-negative or null.")

        # 中文注释：多卡时为各 rank 使用不同随机序列，避免各卡总是丢弃相同批内位置。
        self.seed = (base_seed + int(rank)) % (2**63 - 1)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(self.seed)

        self.total_samples = 0
        self.missing_samples = 0
        self.visible_missing_samples = 0
        self.infrared_missing_samples = 0

    @staticmethod
    def _validate_samples(samples: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(samples, (tuple, list)) or len(samples) != 2:
            raise TypeError(
                "Evaluation modality dropout requires samples=(visible_batch, infrared_batch)."
            )

        visible, infrared = samples
        if not torch.is_tensor(visible) or not torch.is_tensor(infrared):
            raise TypeError("Visible and infrared batches must both be torch tensors.")
        if visible.ndim != 4 or infrared.ndim != 4:
            raise ValueError("Visible and infrared batches must use [B, C, H, W] format.")
        if visible.shape[0] != infrared.shape[0]:
            raise ValueError(
                "Visible and infrared batch sizes differ: "
                f"{visible.shape[0]} vs {infrared.shape[0]}."
            )
        return visible, infrared

    @staticmethod
    def _zero_selected_samples(
        tensor: torch.Tensor, missing_mask: torch.Tensor
    ) -> torch.Tensor:
        # 中文注释：掩码按样本广播到 C/H/W，命中的整幅模态图像被置零。
        keep_mask = (~missing_mask).to(device=tensor.device, dtype=tensor.dtype)
        keep_mask = keep_mask.view(-1, 1, 1, 1)
        return tensor * keep_mask

    def __call__(self, samples):
        if not self.enabled:
            return samples

        visible, infrared = self._validate_samples(samples)
        batch_size = visible.shape[0]

        # 中文注释：每个样本独立进行伯努利抽样，ratio 表示期望缺失比例。
        selected = torch.rand(batch_size, generator=self.generator) < self.ratio

        if self.mode == "visible":
            visible_missing = selected
            infrared_missing = torch.zeros_like(selected)
        elif self.mode == "infrared":
            visible_missing = torch.zeros_like(selected)
            infrared_missing = selected
        else:
            # 中文注释：random 模式只在已选样本中二选一，不会同时丢失两种模态。
            choose_visible = torch.rand(batch_size, generator=self.generator) < 0.5
            visible_missing = selected & choose_visible
            infrared_missing = selected & ~choose_visible

        visible = self._zero_selected_samples(visible, visible_missing)
        infrared = self._zero_selected_samples(infrared, infrared_missing)

        self.total_samples += batch_size
        self.missing_samples += int(selected.sum().item())
        self.visible_missing_samples += int(visible_missing.sum().item())
        self.infrared_missing_samples += int(infrared_missing.sum().item())

        return (visible, infrared)

    def count_tensor(self, device: torch.device) -> torch.Tensor:
        """Return local counters as a tensor so the evaluation engine can reduce them."""
        return torch.tensor(
            [
                self.total_samples,
                self.missing_samples,
                self.visible_missing_samples,
                self.infrared_missing_samples,
            ],
            dtype=torch.long,
            device=device,
        )


class TrainModalDropoutShip:
    """Assign exact, disjoint modality-missing subsets for one training epoch.

    Assignment is based on dataset image IDs rather than batch positions.  All
    DDP ranks therefore agree on the modality state of a sample, while the
    epoch is included in the seed so a new deterministic split is drawn each
    epoch.  Pixel zeroing happens after data augmentation and before the model,
    ensuring the global input entropy of the missing modality is exactly zero.
    """

    def __init__(
        self,
        config: Optional[Dict] = None,
        dataset_ids: Optional[Sequence[int]] = None,
        epoch: int = 0,
    ):
        config = {} if config is None else dict(config)
        self.visible_ratio = float(config.get("visible_missing_ratio", 0.0))
        self.infrared_ratio = float(config.get("infrared_missing_ratio", 0.0))
        for name, ratio in (
            ("visible_missing_ratio", self.visible_ratio),
            ("infrared_missing_ratio", self.infrared_ratio),
        ):
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(
                    f"train_modal_dropout.{name} must be in [0, 1], got {ratio}."
                )
        if self.visible_ratio + self.infrared_ratio > 1.0:
            raise ValueError(
                "train_modal_dropout visible_missing_ratio + "
                "infrared_missing_ratio must not exceed 1."
            )

        requested = bool(config.get("enabled", False))
        self.enabled = requested and (self.visible_ratio + self.infrared_ratio) > 0.0
        self.epoch = int(epoch)
        if self.epoch < 0:
            raise ValueError("Training epoch must be non-negative.")

        self.seed = int(config.get("seed", 2026))
        if self.seed < 0:
            raise ValueError("train_modal_dropout.seed must be non-negative.")

        self.visible_missing_ids = set()
        self.infrared_missing_ids = set()
        self.dataset_size = 0
        self.complete_count = 0
        self.total_samples = 0
        self.visible_missing_samples = 0
        self.infrared_missing_samples = 0

        if not self.enabled:
            return
        if dataset_ids is None:
            raise ValueError(
                "Enabled training modality dropout requires dataset image IDs."
            )

        normalized_ids = [int(image_id) for image_id in dataset_ids]
        if not normalized_ids:
            raise ValueError("Training modality dropout received an empty dataset ID list.")
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("Training dataset image IDs must be unique.")

        self.dataset_size = len(normalized_ids)
        visible_count = int(self.dataset_size * self.visible_ratio + 0.5)
        infrared_count = int(self.dataset_size * self.infrared_ratio + 0.5)
        overflow = visible_count + infrared_count - self.dataset_size
        if overflow > 0:
            infrared_count = max(0, infrared_count - overflow)

        generator = torch.Generator(device="cpu")
        generator.manual_seed((self.seed + self.epoch) % (2**63 - 1))
        permutation = torch.randperm(self.dataset_size, generator=generator).tolist()
        shuffled_ids = [normalized_ids[index] for index in permutation]
        self.visible_missing_ids = set(shuffled_ids[:visible_count])
        self.infrared_missing_ids = set(
            shuffled_ids[visible_count : visible_count + infrared_count]
        )
        self.complete_count = self.dataset_size - visible_count - infrared_count

    def __call__(self, samples, targets):
        if not self.enabled:
            return samples

        visible, infrared = EvalModalDropoutShip._validate_samples(samples)
        if len(targets) != visible.shape[0]:
            raise ValueError(
                "Training modality dropout targets must align with the sample batch."
            )

        image_ids = [int(target["image_id"].item()) for target in targets]
        visible_missing = torch.tensor(
            [image_id in self.visible_missing_ids for image_id in image_ids],
            dtype=torch.bool,
        )
        infrared_missing = torch.tensor(
            [image_id in self.infrared_missing_ids for image_id in image_ids],
            dtype=torch.bool,
        )
        if torch.any(visible_missing & infrared_missing):
            raise RuntimeError("A training sample was assigned both modalities missing.")

        visible = EvalModalDropoutShip._zero_selected_samples(
            visible, visible_missing
        )
        infrared = EvalModalDropoutShip._zero_selected_samples(
            infrared, infrared_missing
        )

        self.total_samples += len(image_ids)
        self.visible_missing_samples += int(visible_missing.sum().item())
        self.infrared_missing_samples += int(infrared_missing.sum().item())
        return visible, infrared

    @property
    def planned_counts(self) -> Dict[str, int]:
        return {
            "total": self.dataset_size,
            "visible_missing": len(self.visible_missing_ids),
            "infrared_missing": len(self.infrared_missing_ids),
            "complete": self.complete_count,
        }

    def count_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(
            [
                self.total_samples,
                self.visible_missing_samples,
                self.infrared_missing_samples,
            ],
            dtype=torch.long,
            device=device,
        )
