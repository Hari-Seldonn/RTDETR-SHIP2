"""Report parameter count and inference FLOPs for RT-DETR-CMAFF-Ship."""

import argparse
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# 中文注释：独立导入新模块完成注册，不需要修改原包的 __init__.py。
import src.nn.backbone.cmaff_ship  # noqa: F401, E402
import src.zoo.rtdetr.rtdetr_cmaff_ship  # noqa: F401, E402

from src.core import YAMLConfig  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile Params(M) and FLOPs(G) of RT-DETR-CMAFF-Ship."
    )
    parser.add_argument(
        "--config",
        "-c",
        default="configs/rtdetr/rtdetr_r18vd_rgbir_cmaff_ship.yml",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--profile-iters", type=int, default=1)
    parser.add_argument(
        "--num-queries",
        type=int,
        default=None,
        help="Testing override. Leave unset to use the configured 300 queries.",
    )
    return parser.parse_args()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_model(args, device):
    if args.imgsz <= 0:
        raise ValueError("--imgsz must be positive.")
    if args.batch <= 0:
        raise ValueError("--batch must be positive.")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative.")
    if args.profile_iters <= 0:
        raise ValueError("--profile-iters must be positive.")
    if args.num_queries is not None and args.num_queries <= 0:
        raise ValueError("--num-queries must be positive when provided.")

    decoder_override = {"eval_spatial_size": [args.imgsz, args.imgsz]}
    if args.num_queries is not None:
        decoder_override["num_queries"] = args.num_queries

    cfg = YAMLConfig(
        args.config,
        # 中文注释：统计结构不需要下载预训练权重，参数量和FLOPs不受权重数值影响。
        PResNetShip={"pretrained": False},
        RTDETRCMAFFShip={"multi_scale": None},
        HybridEncoder={"eval_spatial_size": [args.imgsz, args.imgsz]},
        RTDETRTransformer=decoder_override,
    )
    return cfg.model.to(device).eval()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    model = build_model(args, device)
    visible = torch.randn(args.batch, 3, args.imgsz, args.imgsz, device=device)
    infrared = torch.randn(args.batch, 1, args.imgsz, args.imgsz, device=device)
    samples = (visible, infrared)

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    cmaff_params = sum(parameter.numel() for parameter in model.fusion.parameters())

    # 中文注释：先预热，避免参数初始化和首次算子准备混入正式统计过程。
    with torch.no_grad():
        for _ in range(args.warmup):
            model(samples)
        synchronize(device)

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    with torch.no_grad():
        with profile(activities=activities, with_flops=True) as profiler:
            for _ in range(args.profile_iters):
                model(samples)
            synchronize(device)

    total_flops = sum(event.flops or 0 for event in profiler.key_averages())
    flops_per_forward = total_flops / args.profile_iters
    flops_per_pair = flops_per_forward / args.batch

    print("=" * 62)
    print("RT-DETR + CMAFF complexity report")
    print(f"Config              : {args.config}")
    print(f"Input visible       : [{args.batch}, 3, {args.imgsz}, {args.imgsz}]")
    print(f"Input infrared      : [{args.batch}, 1, {args.imgsz}, {args.imgsz}]")
    print(f"Queries             : {args.num_queries or 300}")
    print(f"Params (M)          : {total_params / 1e6:.6f}")
    print(f"Trainable Params (M): {trainable_params / 1e6:.6f}")
    print(f"CMAFF Params (M)    : {cmaff_params / 1e6:.6f}")
    print(f"FLOPs (G), batch    : {flops_per_forward / 1e9:.6f}")
    print(f"FLOPs (G), per pair : {flops_per_pair / 1e9:.6f}")
    print("=" * 62)
    print(
        "Convention: one multiplication and one addition count as two FLOPs. "
        "PyTorch profiler reports FLOPs for supported operators such as "
        "convolution and matrix multiplication; small element-wise operators "
        "may not be included."
    )


if __name__ == "__main__":
    main()
