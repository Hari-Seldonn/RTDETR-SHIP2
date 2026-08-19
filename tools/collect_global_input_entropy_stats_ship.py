"""Collect clean RGB/IR training-set entropy statistics for calibration.

This standalone tool reuses ``GlobalInputEntropyReliability`` directly, so
RGB luminance conversion, paired common min/max normalization, hard histogram,
and normalized Shannon entropy are identical to the detector implementation.
It never applies evaluation-time modality dropout.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core import YAMLConfig  # noqa: E402
from src.nn.backbone.cmaff_global_input_entropy_ship import (  # noqa: E402
    GlobalInputEntropyReliability,
)


DEFAULT_CONFIG = (
    "configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship.yml"
)
DEFAULT_OUTPUT_DIR = "output/global_input_entropy_calibration_ship"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    # DataLoader assigns each worker a deterministic torch initial seed.
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def _distribution_summary(values: Sequence[float]) -> Dict[str, float]:
    """Return robust and conventional scalar statistics."""
    if not values:
        raise ValueError("Cannot summarize an empty entropy collection.")

    tensor = torch.as_tensor(values, dtype=torch.float64)
    q1, median, q3 = torch.quantile(
        tensor,
        torch.tensor([0.25, 0.50, 0.75], dtype=torch.float64),
    ).tolist()
    return {
        "count": int(tensor.numel()),
        "minimum": float(tensor.min().item()),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "maximum": float(tensor.max().item()),
        "mean": float(tensor.mean().item()),
        # Population std describes this collected calibration population.
        "std": float(tensor.std(unbiased=False).item()),
    }


def _pair_file_names(dataset) -> Dict[int, Dict[str, str]]:
    records = getattr(dataset, "_records", None)
    if records is None:
        return {}
    return {
        int(record["image_id"]): {
            "visible_file": Path(record["visible_path"]).name,
            "infrared_file": Path(record["infrared_path"]).name,
        }
        for record in records
    }


def _make_complete_loader(configured_loader, args) -> DataLoader:
    """Keep configured train transforms but visit every sample exactly once/pass."""
    batch_size = (
        configured_loader.batch_size if args.batch_size is None else args.batch_size
    )
    num_workers = (
        configured_loader.num_workers if args.num_workers is None else args.num_workers
    )
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if num_workers < 0:
        raise ValueError("--num-workers must be non-negative.")

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    return DataLoader(
        configured_loader.dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=configured_loader.collate_fn,
        pin_memory=configured_loader.pin_memory,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def _write_sample_csv(path: Path, records: List[Dict]) -> None:
    columns = [
        "pass_index",
        "image_id",
        "visible_file",
        "infrared_file",
        "visible_entropy",
        "infrared_entropy",
        "visible_weight_uncalibrated",
        "infrared_weight_uncalibrated",
        "visible_all_zero",
        "infrared_all_zero",
        "used_for_calibration",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def collect(args) -> Dict:
    if args.passes <= 0:
        raise ValueError("--passes must be positive.")
    if args.print_freq <= 0:
        raise ValueError("--print-freq must be positive.")

    _set_seed(args.seed)
    device = _resolve_device(args.device)
    cfg = YAMLConfig(args.config)
    configured_loader = cfg.train_dataloader
    loader = _make_complete_loader(configured_loader, args)

    entropy_cfg = cfg.yaml_cfg.get("GlobalInputEntropyReliability", {})
    estimator = GlobalInputEntropyReliability(
        num_bins=int(entropy_cfg.get("num_bins", 32)),
        temperature=float(entropy_cfg.get("temperature", 0.25)),
        eps=float(entropy_cfg.get("eps", 1e-8)),
        # 统计脚本中的旧权重列必须保持“直接熵差”定义；中位数/IQR 正是
        # 本脚本要重新计算的目标，不能反过来参与当前这次统计。
        use_modality_calibration=False,
    ).to(device)
    estimator.eval()

    dataset = loader.dataset
    pair_names = _pair_file_names(dataset)
    sample_records: List[Dict] = []
    visible_entropies: List[float] = []
    infrared_entropies: List[float] = []
    entropy_deltas: List[float] = []
    visible_weights: List[float] = []
    infrared_weights: List[float] = []
    excluded_all_zero = 0

    print(
        "Collecting clean paired training entropy: "
        f"samples={len(dataset)}, passes={args.passes}, device={device}, "
        f"num_bins={estimator.num_bins}, temperature={estimator.temperature}"
    )

    for pass_index in range(args.passes):
        for batch_index, (samples, targets) in enumerate(loader):
            visible, infrared = samples
            visible = visible.to(device, non_blocking=True)
            infrared = infrared.to(device, non_blocking=True)

            (
                visible_weight,
                infrared_weight,
                visible_entropy,
                infrared_entropy,
            ) = estimator(visible, infrared)

            batch_size = visible.shape[0]
            visible_zero = (
                visible.detach().float().abs().reshape(batch_size, -1).amax(dim=1)
                == 0
            ).cpu()
            infrared_zero = (
                infrared.detach().float().abs().reshape(batch_size, -1).amax(dim=1)
                == 0
            ).cpu()
            visible_entropy = visible_entropy.cpu()
            infrared_entropy = infrared_entropy.cpu()
            visible_weight = visible_weight.float().reshape(-1).cpu()
            infrared_weight = infrared_weight.float().reshape(-1).cpu()

            for index, target in enumerate(targets):
                image_id = int(target["image_id"].item())
                names = pair_names.get(image_id, {})
                rgb_zero = bool(visible_zero[index].item())
                ir_zero = bool(infrared_zero[index].item())
                used = not rgb_zero and not ir_zero
                h_rgb = float(visible_entropy[index].item())
                h_ir = float(infrared_entropy[index].item())
                w_rgb = float(visible_weight[index].item())
                w_ir = float(infrared_weight[index].item())
                sample_records.append(
                    {
                        "pass_index": pass_index + 1,
                        "image_id": image_id,
                        "visible_file": names.get("visible_file", ""),
                        "infrared_file": names.get("infrared_file", ""),
                        "visible_entropy": f"{h_rgb:.10f}",
                        "infrared_entropy": f"{h_ir:.10f}",
                        "visible_weight_uncalibrated": f"{w_rgb:.10f}",
                        "infrared_weight_uncalibrated": f"{w_ir:.10f}",
                        "visible_all_zero": int(rgb_zero),
                        "infrared_all_zero": int(ir_zero),
                        "used_for_calibration": int(used),
                    }
                )
                if used:
                    visible_entropies.append(h_rgb)
                    infrared_entropies.append(h_ir)
                    entropy_deltas.append(h_rgb - h_ir)
                    visible_weights.append(w_rgb)
                    infrared_weights.append(w_ir)
                else:
                    excluded_all_zero += 1

            if (batch_index + 1) % args.print_freq == 0:
                print(
                    f"pass={pass_index + 1}/{args.passes}, "
                    f"batch={batch_index + 1}/{len(loader)}, "
                    f"observations={len(sample_records)}"
                )

    if not visible_entropies:
        raise RuntimeError("No non-zero paired samples were available for calibration.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "train_entropy_samples.csv"
    json_path = output_dir / "train_entropy_calibration.json"
    _write_sample_csv(csv_path, sample_records)

    summary = {
        "config": str(Path(args.config).resolve()),
        "dataset_split": "train",
        "transform_pipeline": (
            "configured train_dataloader transforms; normal paired inputs; "
            "no modality dropout"
        ),
        "seed": int(args.seed),
        "passes": int(args.passes),
        "unique_dataset_pairs": int(len(dataset)),
        "total_observations": int(len(sample_records)),
        "calibration_observations": int(len(visible_entropies)),
        "excluded_all_zero_observations": int(excluded_all_zero),
        "entropy_estimator": {
            "num_bins": estimator.num_bins,
            "temperature": estimator.temperature,
            "eps": estimator.eps,
            "rgb_luminance": "0.299 * R + 0.587 * G + 0.114 * B",
            "normalization": "paired common min/max per sample",
        },
        "visible_entropy": _distribution_summary(visible_entropies),
        "infrared_entropy": _distribution_summary(infrared_entropies),
        "entropy_delta_rgb_minus_ir": _distribution_summary(entropy_deltas),
        "uncalibrated_visible_weight": _distribution_summary(visible_weights),
        "uncalibrated_infrared_weight": _distribution_summary(infrared_weights),
        "sample_csv": str(csv_path.resolve()),
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)

    print("\nCalibration entropy statistics:")
    for name in ("visible_entropy", "infrared_entropy"):
        stats = summary[name]
        print(
            f"{name}: count={stats['count']}, median={stats['median']:.10f}, "
            f"q1={stats['q1']:.10f}, q3={stats['q3']:.10f}, "
            f"iqr={stats['iqr']:.10f}, mean={stats['mean']:.10f}, "
            f"std={stats['std']:.10f}"
        )
    print(
        "Uncalibrated mean weights: "
        f"RGB={summary['uncalibrated_visible_weight']['mean']:.10f}, "
        f"IR={summary['uncalibrated_infrared_weight']['mean']:.10f}"
    )
    print(f"Sample entropies: {csv_path.resolve()}")
    print(f"Calibration summary: {json_path.resolve()}")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Collect clean paired ship training-set RGB-luminance/IR entropy "
            "statistics for modality-independent calibration."
        )
    )
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help=(
            "Number of complete training-set passes. Values greater than one "
            "sample additional realizations of configured random transforms."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--device",
        default="auto",
        help="Entropy computation device: auto, cpu, cuda, or cuda:N.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--print-freq", type=int, default=50)
    return parser.parse_args()


if __name__ == "__main__":
    collect(parse_args())
