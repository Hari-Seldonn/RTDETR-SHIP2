"""Paired visible/infrared inference for RT-DETR-Ship."""

import argparse
import os
import sys

import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig  # noqa: E402


SHIP_CLASS_NAMES = ["Passenger", "Fishing", "Cargo", "Buoy", "Tug", "haijing", "SAR"]


def _load_checkpoint_state(path):
    checkpoint = torch.load(path, map_location="cpu")
    if "ema" in checkpoint:
        return checkpoint["ema"]["module"]
    if "model" in checkpoint:
        return checkpoint["model"]
    return checkpoint


def _draw_predictions(image, result, threshold):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for label, box, score in zip(result["labels"], result["boxes"], result["scores"]):
        confidence = float(score)
        if confidence < threshold:
            continue
        class_id = int(label)
        class_name = (
            SHIP_CLASS_NAMES[class_id]
            if 0 <= class_id < len(SHIP_CLASS_NAMES)
            else str(class_id)
        )
        xyxy = [float(value) for value in box]
        draw.rectangle(xyxy, outline="red", width=2)
        draw.text(
            (xyxy[0], xyxy[1]),
            f"{class_name} {confidence:.2f}",
            fill="red",
            font=font,
        )


@torch.no_grad()
def main(args):
    config = YAMLConfig(args.config, resume=args.resume)
    model = config.model
    model.load_state_dict(_load_checkpoint_state(args.resume))
    model = model.deploy().to(args.device)
    postprocessor = config.postprocessor.to(args.device)

    visible_image = Image.open(args.visible).convert("RGB")
    infrared_image = Image.open(args.infrared).convert("L")
    if visible_image.size != infrared_image.size:
        raise ValueError(
            f"Paired image sizes differ: visible={visible_image.size}, "
            f"infrared={infrared_image.size}."
        )

    width, height = visible_image.size
    preprocess = transforms.Compose(
        [transforms.Resize((640, 640)), transforms.ToTensor()]
    )
    visible_tensor = preprocess(visible_image).unsqueeze(0).to(args.device)
    infrared_tensor = preprocess(infrared_image).unsqueeze(0).to(args.device)

    outputs = model((visible_tensor, infrared_tensor))
    original_size = torch.tensor([[width, height]], device=args.device)
    result = postprocessor(outputs, original_size)[0]
    result = {key: value.detach().cpu() for key, value in result.items()}

    output_image = visible_image.copy()
    _draw_predictions(output_image, result, args.threshold)
    output_image.save(args.output)
    print(f"Saved paired-modality detections to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        default="configs/rtdetr/rtdetr_r18vd_rgbir_ship.yml",
    )
    parser.add_argument("--resume", "-r", required=True)
    parser.add_argument("--visible", required=True)
    parser.add_argument("--infrared", required=True)
    parser.add_argument("--output", default="results_ship.jpg")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    main(parser.parse_args())
