"""Train or evaluate the isolated RT-DETR-CMAFF-Ship variant."""

import argparse
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# 中文注释：只在这个新入口中导入并注册 CMAFF 类，原有 train.py 和包初始化文件无需修改。
import src.nn.backbone.cmaff_ship  # noqa: F401, E402
import src.zoo.rtdetr.rtdetr_cmaff_ship  # noqa: F401, E402

from train import main  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train/evaluate RT-DETR-Ship with P3/P4/P5 CMAFF fusion."
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_ship.yml",
    )
    parser.add_argument("--resume", "-r", type=str)
    parser.add_argument("--tuning", "-t", type=str)
    parser.add_argument("--test-only", action="store_true", default=False)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--seed", type=int, help="seed")
    parser.add_argument(
        "--eval-missing-modality",
        choices=("none", "visible", "infrared", "random"),
        default=None,
        help="Evaluation-only missing modality.",
    )
    parser.add_argument(
        "--eval-missing-ratio",
        type=float,
        default=None,
        help="Per-sample modality-missing probability in [0, 1].",
    )
    parser.add_argument(
        "--eval-missing-seed",
        type=int,
        default=None,
        help="Optional fixed seed; omit it to resample missing samples each run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
