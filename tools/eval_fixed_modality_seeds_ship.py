"""Evaluate fixed visible/infrared modality dropout over multiple seeds.

The script runs every requested ``modality x ratio x seed`` condition through
``tools/train_cmaff_ship.py --test-only``.  It reads the full-precision COCO
arrays from ``eval.pth`` after every run, then writes per-run metrics and
mean/sample-standard-deviation summaries to one results directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import YAMLConfig  # noqa: E402


METRIC_SPECS: Tuple[Tuple[str, bool, Optional[float], str, int], ...] = (
    ("AP", True, None, "all", 100),
    ("AP50", True, 0.50, "all", 100),
    ("AP75", True, 0.75, "all", 100),
    ("AP_small", True, None, "small", 100),
    ("AP_medium", True, None, "medium", 100),
    ("AP_large", True, None, "large", 100),
    ("AR1", False, None, "all", 1),
    ("AR10", False, None, "all", 10),
    ("AR100", False, None, "all", 100),
    ("AR_small", False, None, "small", 100),
    ("AR_medium", False, None, "medium", 100),
    ("AR_large", False, None, "large", 100),
)
METRIC_NAMES = tuple(spec[0] for spec in METRIC_SPECS)

MODEL_ENTRYPOINTS = {
    "RTDETRCMAFFShip": "tools/train_cmaff_ship.py",
    "RTDETRCMAFFGlobalInputEntropyShip": (
        "tools/train_cmaff_global_input_entropy_ship.py"
    ),
}

_DROPOUT_SUMMARY_PATTERN = re.compile(
    r"missing=(\d+)/(\d+)\s+\(([0-9.]+)\),\s*"
    r"visible_missing=(\d+),\s*infrared_missing=(\d+)"
)


def _resolve_from_project(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def resolve_eval_entrypoint(
    model_name: str,
    requested_entrypoint: Optional[str] = None,
) -> Path:
    """Resolve the registration entrypoint required by the configured model."""
    if requested_entrypoint is not None:
        entrypoint = _resolve_from_project(requested_entrypoint)
    else:
        relative_entrypoint = MODEL_ENTRYPOINTS.get(model_name)
        if relative_entrypoint is None:
            choices = ", ".join(sorted(MODEL_ENTRYPOINTS))
            raise ValueError(
                f"No automatic evaluation entrypoint is registered for model "
                f"'{model_name}'. Known models: {choices}. Pass --entrypoint explicitly."
            )
        entrypoint = _resolve_from_project(relative_entrypoint)

    if not entrypoint.is_file():
        raise FileNotFoundError(f"Evaluation entrypoint was not found: {entrypoint}")
    return entrypoint


def _load_torch_file(path: Path):
    # PyTorch 2.6 changed torch.load's default to weights_only=True.  COCO eval
    # files contain a Params object, so explicitly request the trusted local
    # file's complete payload when the installed PyTorch supports the argument.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _coco_summarize(
    eval_data: Dict,
    use_precision: bool,
    iou_threshold: Optional[float],
    area_label: str,
    max_detections: int,
) -> Optional[float]:
    params = eval_data["params"]
    area_labels = list(params.areaRngLbl)
    max_dets = list(params.maxDets)
    if area_label not in area_labels:
        return None
    if max_detections not in max_dets:
        return None

    if use_precision:
        values = np.asarray(eval_data["precision"])
        area_axis = 3
        max_det_axis = 4
    else:
        values = np.asarray(eval_data["recall"])
        area_axis = 2
        max_det_axis = 3

    if iou_threshold is not None:
        iou_indices = np.flatnonzero(
            np.isclose(np.asarray(params.iouThrs), iou_threshold)
        )
        if iou_indices.size == 0:
            return None
        values = np.take(values, iou_indices, axis=0)

    values = np.take(values, [area_labels.index(area_label)], axis=area_axis)
    values = np.take(values, [max_dets.index(max_detections)], axis=max_det_axis)
    valid_values = values[values > -1]
    if valid_values.size == 0:
        return None
    return float(np.mean(valid_values))


def coco_bbox_stats_from_eval(eval_data: Dict) -> Dict[str, Optional[float]]:
    """Reproduce the 12 standard COCO bbox summary metrics at full precision."""
    required = {"params", "precision", "recall"}
    missing = required.difference(eval_data)
    if missing:
        raise KeyError(f"COCO eval data is missing keys: {sorted(missing)}")

    return {
        name: _coco_summarize(
            eval_data,
            use_precision,
            iou_threshold,
            area_label,
            max_detections,
        )
        for name, use_precision, iou_threshold, area_label, max_detections in METRIC_SPECS
    }


def parse_dropout_summary(output: str) -> Dict[str, float]:
    matches = _DROPOUT_SUMMARY_PATTERN.findall(output)
    if not matches:
        raise ValueError("Evaluation output contains no modality-dropout summary.")
    missing, total, actual_ratio, visible_missing, infrared_missing = matches[-1]
    return {
        "missing_samples": int(missing),
        "total_samples": int(total),
        "actual_ratio": float(actual_ratio),
        "visible_missing_samples": int(visible_missing),
        "infrared_missing_samples": int(infrared_missing),
    }


def _mean_sample_std(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    valid = [float(value) for value in values if value is not None and math.isfinite(value)]
    if not valid:
        return {"mean": None, "std": None, "count": 0}
    return {
        "mean": statistics.fmean(valid),
        "std": statistics.stdev(valid) if len(valid) > 1 else 0.0,
        "count": len(valid),
    }


def summarize_runs(runs: Sequence[Dict]) -> List[Dict]:
    grouped: Dict[Tuple[str, float], List[Dict]] = {}
    for run in runs:
        key = (str(run["modality"]), float(run["target_ratio"]))
        grouped.setdefault(key, []).append(run)

    summaries = []
    for (modality, target_ratio), group in sorted(grouped.items()):
        summary = {
            "modality": modality,
            "target_ratio": target_ratio,
            "runs": len(group),
            "seeds": sorted(int(run["seed"]) for run in group),
            "actual_ratio": _mean_sample_std(
                run.get("actual_ratio") for run in group
            ),
            "metrics": {
                metric: _mean_sample_std(run["metrics"].get(metric) for run in group)
                for metric in METRIC_NAMES
            },
        }
        summaries.append(summary)
    return summaries


def _ratio_slug(ratio: float) -> str:
    return f"{int(round(ratio * 100)):03d}"


def _run_key(modality: str, ratio: float, seed: int) -> Tuple[str, str, int]:
    return modality, f"{ratio:.8f}", int(seed)


def _stream_command(
    command: Sequence[str],
    log_path: Path,
    quiet: bool,
) -> str:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    output_lines: List[str] = []
    with log_path.open("w", encoding="utf-8") as log_stream:
        process = subprocess.Popen(
            list(command),
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            output_lines.append(line)
            log_stream.write(line)
            log_stream.flush()
            if not quiet:
                print(line, end="", flush=True)
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(
            f"Evaluation command failed with exit code {return_code}. Log: {log_path}"
        )
    return "".join(output_lines)


def _build_eval_command(
    entrypoint: Path,
    config: Path,
    checkpoint: str,
    modality: str,
    ratio: float,
    seed: int,
    nproc_per_node: int,
) -> List[str]:
    eval_args = [
        str(entrypoint),
        "-c",
        str(config),
        "-r",
        checkpoint,
        "--test-only",
        "--eval-missing-modality",
        modality,
        "--eval-missing-ratio",
        str(ratio),
        "--eval-missing-seed",
        str(seed),
        "--seed",
        str(seed),
    ]
    if nproc_per_node == 1:
        return [sys.executable, *eval_args]
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        *eval_args,
    ]


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_value(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def _summary_text(summaries: Sequence[Dict]) -> str:
    lines = [
        "Fixed-modality missing evaluation summary",
        "Standard deviation: sample standard deviation (N-1)",
        "",
    ]
    for summary in summaries:
        actual = summary["actual_ratio"]
        lines.extend(
            [
                (
                    f"Condition: {summary['modality']} missing, "
                    f"target={summary['target_ratio']:.0%}, runs={summary['runs']}, "
                    f"seeds={summary['seeds']}"
                ),
                (
                    "  actual_ratio: "
                    f"{_format_value(actual['mean'])} +/- {_format_value(actual['std'])}"
                ),
            ]
        )
        for metric in METRIC_NAMES:
            stats = summary["metrics"][metric]
            lines.append(
                f"  {metric:10s}: {_format_value(stats['mean'])} +/- "
                f"{_format_value(stats['std'])}"
            )
        lines.append("")
    return "\n".join(lines)


def write_reports(
    results_dir: Path,
    runs: Sequence[Dict],
    metadata: Dict,
    print_to_console: bool = False,
) -> None:
    summaries = summarize_runs(runs)

    with (results_dir / "runs.json").open("w", encoding="utf-8") as stream:
        json.dump(list(runs), stream, ensure_ascii=False, indent=2, allow_nan=False)

    report = {"metadata": metadata, "summaries": summaries}
    with (results_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)

    run_rows = []
    for run in runs:
        row = {
            "modality": run["modality"],
            "target_ratio": run["target_ratio"],
            "seed": run["seed"],
            "actual_ratio": run["actual_ratio"],
            "missing_samples": run["missing_samples"],
            "total_samples": run["total_samples"],
            "visible_missing_samples": run["visible_missing_samples"],
            "infrared_missing_samples": run["infrared_missing_samples"],
        }
        row.update(run["metrics"])
        run_rows.append(row)
    _write_csv(
        results_dir / "runs.csv",
        [
            "modality",
            "target_ratio",
            "seed",
            "actual_ratio",
            "missing_samples",
            "total_samples",
            "visible_missing_samples",
            "infrared_missing_samples",
            *METRIC_NAMES,
        ],
        run_rows,
    )

    summary_rows = []
    for summary in summaries:
        row = {
            "modality": summary["modality"],
            "target_ratio": summary["target_ratio"],
            "runs": summary["runs"],
            "seeds": " ".join(str(seed) for seed in summary["seeds"]),
            "actual_ratio_mean": summary["actual_ratio"]["mean"],
            "actual_ratio_std": summary["actual_ratio"]["std"],
        }
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = summary["metrics"][metric]["mean"]
            row[f"{metric}_std"] = summary["metrics"][metric]["std"]
        summary_rows.append(row)
    summary_fields = [
        "modality",
        "target_ratio",
        "runs",
        "seeds",
        "actual_ratio_mean",
        "actual_ratio_std",
    ]
    for metric in METRIC_NAMES:
        summary_fields.extend((f"{metric}_mean", f"{metric}_std"))
    _write_csv(results_dir / "summary.csv", summary_fields, summary_rows)

    text = _summary_text(summaries)
    (results_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    if print_to_console:
        print("\n" + text)
        print(f"Results directory: {results_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed RGB/IR missing-modality evaluation over multiple ratios "
            "and seeds, then report mean and sample standard deviation."
        )
    )
    parser.add_argument(
        "--config",
        "-c",
        default="configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_ship.yml",
    )
    parser.add_argument("--checkpoint", "-r", required=True)
    parser.add_argument(
        "--entrypoint",
        default=None,
        help=(
            "Optional train/test entrypoint. By default it is selected from "
            "the model name in the merged YAML config."
        ),
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=("visible", "infrared"),
        default=("visible", "infrared"),
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=(0.25, 0.50, 0.75),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=(2026, 2027, 2028, 2029, 2030),
    )
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="Number of GPUs/processes used by each evaluation run.",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Result directory. Default: evaluation_results/<timestamp>.",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Reuse completed runs from runs.json in an existing results directory.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Write full evaluation output to logs without echoing every line.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.nproc_per_node <= 0:
        raise ValueError("--nproc-per-node must be positive.")
    if not args.seeds:
        raise ValueError("At least one seed is required.")
    if any(seed < 0 for seed in args.seeds):
        raise ValueError("Seeds must be non-negative.")
    if not args.ratios or any(not 0.0 < ratio <= 1.0 for ratio in args.ratios):
        raise ValueError("Every missing ratio must be in (0, 1].")

    config_path = _resolve_from_project(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config was not found: {config_path}")

    checkpoint = args.checkpoint
    if not checkpoint.startswith(("http://", "https://")):
        checkpoint_path = _resolve_from_project(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint was not found: {checkpoint_path}")
        checkpoint = str(checkpoint_path)

    cfg = YAMLConfig(str(config_path))
    model_name = str(cfg.yaml_cfg.get("model", ""))
    entrypoint = resolve_eval_entrypoint(model_name, args.entrypoint)
    configured_output = Path(cfg.output_dir).expanduser()
    if not configured_output.is_absolute():
        configured_output = PROJECT_ROOT / configured_output
    eval_path = configured_output.resolve() / "eval.pth"

    if args.results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = PROJECT_ROOT / "evaluation_results" / f"fixed_modalities_{timestamp}"
    else:
        results_dir = _resolve_from_project(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    per_run_dir = results_dir / "per_run"
    per_run_dir.mkdir(exist_ok=True)

    runs_path = results_dir / "runs.json"
    runs: List[Dict] = []
    if args.resume_existing and runs_path.is_file():
        runs = json.loads(runs_path.read_text(encoding="utf-8"))
    elif runs_path.exists():
        raise FileExistsError(
            f"{runs_path} already exists. Use --resume-existing or another --results-dir."
        )

    metadata = {
        "created_at": datetime.now().isoformat(),
        "project_root": str(PROJECT_ROOT),
        "config": str(config_path),
        "checkpoint": checkpoint,
        "model": model_name,
        "entrypoint": str(entrypoint),
        "model_output_dir": str(configured_output.resolve()),
        "modalities": list(args.modalities),
        "ratios": list(args.ratios),
        "seeds": list(args.seeds),
        "nproc_per_node": args.nproc_per_node,
        "std_definition": "sample standard deviation (N-1)",
    }

    completed = {
        _run_key(run["modality"], float(run["target_ratio"]), int(run["seed"]))
        for run in runs
    }
    total_runs = len(args.modalities) * len(args.ratios) * len(args.seeds)
    current_index = 0

    for modality in args.modalities:
        for ratio in args.ratios:
            for seed in args.seeds:
                current_index += 1
                key = _run_key(modality, ratio, seed)
                if key in completed:
                    print(
                        f"[{current_index}/{total_runs}] Skip completed: "
                        f"{modality} ratio={ratio:.2f} seed={seed}"
                    )
                    continue

                slug = f"{modality}_ratio{_ratio_slug(ratio)}_seed{seed}"
                log_path = logs_dir / f"{slug}.log"
                command = _build_eval_command(
                    entrypoint,
                    config_path,
                    checkpoint,
                    modality,
                    ratio,
                    seed,
                    args.nproc_per_node,
                )
                print(
                    f"\n[{current_index}/{total_runs}] Run: "
                    f"{modality} missing, ratio={ratio:.0%}, seed={seed}"
                )
                print("Command:", " ".join(command))

                previous_mtime = eval_path.stat().st_mtime_ns if eval_path.exists() else None
                output = _stream_command(command, log_path, args.quiet)
                if not eval_path.is_file():
                    raise FileNotFoundError(
                        f"Evaluation succeeded but did not create {eval_path}."
                    )
                if previous_mtime is not None and eval_path.stat().st_mtime_ns <= previous_mtime:
                    print(
                        f"Warning: {eval_path} modification time did not advance; "
                        "verify that the configured output_dir is correct."
                    )

                eval_data = _load_torch_file(eval_path)
                metrics = coco_bbox_stats_from_eval(eval_data)
                dropout = parse_dropout_summary(output)
                run = {
                    "modality": modality,
                    "target_ratio": float(ratio),
                    "seed": int(seed),
                    **dropout,
                    "metrics": metrics,
                    "log": str(log_path),
                }
                runs.append(run)
                completed.add(key)
                (per_run_dir / f"{slug}.json").write_text(
                    json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                # Persist partial progress so an interrupted 30-run job can resume.
                write_reports(results_dir, runs, metadata)

    write_reports(results_dir, runs, metadata, print_to_console=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
