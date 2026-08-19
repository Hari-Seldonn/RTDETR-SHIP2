"""Train/evaluate the isolated global-input-entropy CMAFF ship variant."""

import argparse
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# 新入口只注册新变体；原 train_cmaff_ship.py 和原模型文件不做修改。
import src.nn.backbone.cmaff_global_input_entropy_ship  # noqa: F401, E402
import src.zoo.rtdetr.rtdetr_cmaff_global_input_entropy_ship  # noqa: F401, E402

from train import main  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train/evaluate RT-DETR-Ship with RGB-luminance/IR global "
            "input-image entropy reliability."
        )
    )
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=(
            "configs/rtdetr/"
            "rtdetr_r18vd_rgbir_cmaff_global_input_entropy_ship.yml"
        ),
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
        help="Optional fixed seed for reproducible modality dropout.",
    )
    entropy_output_group = parser.add_mutually_exclusive_group()
    entropy_output_group.add_argument(
        "--print-entropy-weights",
        dest="print_entropy_weights",
        action="store_true",
        help=(
            "Print sample-wise RGB/IR input entropy and reliability weights "
            "during test-only evaluation."
        ),
    )
    entropy_output_group.add_argument(
        "--no-print-entropy-weights",
        dest="print_entropy_weights",
        action="store_false",
        help="Disable sample-wise entropy-weight output.",
    )
    # 中文注释（相对旧入口的新增逻辑）：完整模态缺失（ratio=1）测试默认打印
    # 每一对样本的输入熵和权重；部分缺失测试需显式添加 --print-entropy-weights，
    # 避免批量多 seed 评估产生过大的日志。
    parser.set_defaults(print_entropy_weights=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
