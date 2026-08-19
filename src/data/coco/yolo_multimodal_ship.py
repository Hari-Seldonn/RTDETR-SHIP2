"""YOLO-format paired visible/infrared dataset used by RT-DETR-Ship."""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from pycocotools.coco import COCO

from src.core import register
from ..torchvision_compat_ship import (
    datapoints,
    disable_beta_transforms_warning,
    make_bounding_box,
)


__all__ = ["YoloMultimodalDatasetShip"]

disable_beta_transforms_warning()


_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _replace_path_part(path: Path, source: str, target: str) -> Path:
    parts = list(path.parts)
    indices = [index for index, part in enumerate(parts) if part == source]
    if not indices:
        raise ValueError(f"Path '{path}' does not contain directory component '{source}'.")
    parts[indices[-1]] = target
    return Path(*parts)


def _resolve_yaml_path(data_yaml: str) -> Path:
    path = Path(data_yaml).expanduser()
    if path.is_file():
        return path.resolve()
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[3]
        project_path = project_root / path
        if project_path.is_file():
            return project_path.resolve()
    raise FileNotFoundError(f"Dataset YAML was not found: {data_yaml}")


def _resolve_split_path(spec: Dict, yaml_path: Path, split: str) -> Path:
    if split not in spec:
        raise KeyError(f"Dataset YAML '{yaml_path}' has no '{split}' entry.")

    split_path = Path(str(spec[split])).expanduser()
    if split_path.is_absolute():
        return split_path

    base = spec.get("path")
    if base is None:
        base_path = yaml_path.parent
    else:
        base_path = Path(str(base)).expanduser()
        if not base_path.is_absolute():
            base_path = yaml_path.parent / base_path
    return (base_path / split_path).resolve()


def _parse_class_names(spec: Dict, num_classes: int) -> List[str]:
    names = spec.get("names")
    if isinstance(names, dict):
        normalized = {int(key): str(value) for key, value in names.items()}
        expected = list(range(len(normalized)))
        if sorted(normalized) != expected:
            raise ValueError("Dataset class IDs in 'names' must be contiguous and start at 0.")
        class_names = [normalized[index] for index in expected]
    elif isinstance(names, (list, tuple)):
        class_names = [str(value) for value in names]
    else:
        class_names = [str(index) for index in range(num_classes)]

    yaml_nc = int(spec.get("nc", len(class_names)))
    if yaml_nc != len(class_names):
        raise ValueError(f"Dataset YAML declares nc={yaml_nc}, but contains {len(class_names)} names.")
    if yaml_nc != num_classes:
        raise ValueError(
            f"Dataset YAML declares {yaml_nc} classes, while the model is configured for "
            f"{num_classes}."
        )
    return class_names


@register
class YoloMultimodalDatasetShip(torch.utils.data.Dataset):
    """Load aligned visible/infrared images and visible-branch YOLO labels.

    Geometric transforms receive both images in one torchvision-v2 call, so
    random crop, resize and flip parameters are shared across modalities.
    """

    __inject__ = ["transforms"]
    __share__ = ["num_classes"]

    def __init__(
        self,
        data_yaml,
        split,
        transforms,
        return_masks=False,
        num_classes=7,
        visible_dirname=None,
        infrared_dirname=None,
        visible_prefix=None,
        infrared_prefix=None,
        strict_pairs=True,
    ):
        super().__init__()
        if return_masks:
            raise ValueError("YoloMultimodalDatasetShip currently supports bounding boxes only.")

        self.data_yaml = _resolve_yaml_path(data_yaml)
        with self.data_yaml.open("r", encoding="utf-8") as stream:
            spec = yaml.safe_load(stream) or {}

        if not bool(spec.get("rgb_ir_fusion", True)):
            raise ValueError("The dataset YAML has rgb_ir_fusion disabled.")

        self.split = str(split)
        self.img_folder = _resolve_split_path(spec, self.data_yaml, self.split)
        self.visible_dirname = str(
            visible_dirname or spec.get("rgb_ir_visible_dirname", "visible")
        )
        self.infrared_dirname = str(
            infrared_dirname or spec.get("rgb_ir_infrared_dirname", "infrared")
        )
        self.visible_prefix = str(
            visible_prefix if visible_prefix is not None else spec.get("rgb_ir_visible_prefix", "vis_")
        )
        self.infrared_prefix = str(
            infrared_prefix
            if infrared_prefix is not None
            else spec.get("rgb_ir_infrared_prefix", "inf_")
        )
        self.class_names = _parse_class_names(spec, int(num_classes))
        self.num_classes = int(num_classes)
        self._transforms = transforms
        self.return_masks = False
        self.strict_pairs = bool(strict_pairs)

        if not self.img_folder.is_dir():
            raise FileNotFoundError(
                f"Visible image directory for split '{self.split}' was not found: {self.img_folder}"
            )

        self.infrared_img_folder = _replace_path_part(
            self.img_folder, self.visible_dirname, self.infrared_dirname
        )
        self.label_folder = _replace_path_part(self.img_folder, "images", "labels")

        self._records = self._build_records()
        if not self._records:
            raise RuntimeError(f"No supported images were found under {self.img_folder}.")

        self.ids = [record["image_id"] for record in self._records]
        self.coco = self._build_coco_api()

    def _infrared_path(self, visible_path: Path) -> Path:
        relative = visible_path.relative_to(self.img_folder)
        name = relative.name
        if self.visible_prefix:
            if not name.startswith(self.visible_prefix):
                raise ValueError(
                    f"Visible image '{visible_path}' does not start with prefix "
                    f"'{self.visible_prefix}'."
                )
            name = self.infrared_prefix + name[len(self.visible_prefix) :]
        infrared_relative = relative.with_name(name)
        return self.infrared_img_folder / infrared_relative

    def _label_path(self, visible_path: Path) -> Path:
        relative = visible_path.relative_to(self.img_folder)
        return (self.label_folder / relative).with_suffix(".txt")

    def _load_yolo_labels(
        self, label_path: Path, width: int, height: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        boxes: List[List[float]] = []
        labels: List[int] = []
        if not label_path.is_file():
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

        with label_path.open("r", encoding="utf-8") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(
                        f"Expected 5 YOLO fields in {label_path}:{line_number}, got {len(fields)}."
                    )

                class_value, cx, cy, box_width, box_height = map(float, fields)
                class_id = int(class_value)
                if class_value != class_id or not 0 <= class_id < self.num_classes:
                    raise ValueError(
                        f"Invalid class ID {class_value} in {label_path}:{line_number}."
                    )
                if box_width <= 0 or box_height <= 0:
                    continue

                x1 = max(0.0, (cx - box_width / 2.0) * width)
                y1 = max(0.0, (cy - box_height / 2.0) * height)
                x2 = min(float(width), (cx + box_width / 2.0) * width)
                y2 = min(float(height), (cy + box_height / 2.0) * height)
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(class_id)

        return (
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(labels, dtype=torch.int64),
        )

    def _build_records(self) -> List[Dict]:
        visible_paths = sorted(
            path
            for path in self.img_folder.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        records: List[Dict] = []
        missing_pairs: List[Tuple[Path, Path]] = []

        for image_id, visible_path in enumerate(visible_paths, start=1):
            infrared_path = self._infrared_path(visible_path)
            if not infrared_path.is_file():
                missing_pairs.append((visible_path, infrared_path))
                if self.strict_pairs:
                    continue
                continue

            with Image.open(visible_path) as image:
                width, height = image.size
            boxes, labels = self._load_yolo_labels(
                self._label_path(visible_path), width, height
            )
            records.append(
                {
                    "image_id": image_id,
                    "visible_path": visible_path,
                    "infrared_path": infrared_path,
                    "width": width,
                    "height": height,
                    "boxes": boxes,
                    "labels": labels,
                }
            )

        if missing_pairs and self.strict_pairs:
            examples = "; ".join(
                f"{visible} -> {infrared}" for visible, infrared in missing_pairs[:3]
            )
            raise FileNotFoundError(
                f"Found {len(missing_pairs)} visible images without infrared pairs. "
                f"Examples: {examples}"
            )
        return records

    def _build_coco_api(self) -> COCO:
        dataset = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": class_id, "name": name}
                for class_id, name in enumerate(self.class_names)
            ],
        }
        annotation_id = 1
        for record in self._records:
            dataset["images"].append(
                {
                    "id": record["image_id"],
                    "file_name": record["visible_path"].name,
                    "width": record["width"],
                    "height": record["height"],
                }
            )
            for box, label in zip(record["boxes"].tolist(), record["labels"].tolist()):
                x1, y1, x2, y2 = box
                width = x2 - x1
                height = y2 - y1
                dataset["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": record["image_id"],
                        "category_id": label,
                        "bbox": [x1, y1, width, height],
                        "area": width * height,
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

        coco = COCO()
        coco.dataset = dataset
        coco.createIndex()
        return coco

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int):
        record = self._records[index]
        with Image.open(record["visible_path"]) as image:
            visible = image.convert("RGB")
        with Image.open(record["infrared_path"]) as image:
            infrared = image.convert("L")

        if visible.size != infrared.size:
            # cv2.resize expects dsize=(width, height). Keep the visible image
            # and its annotations as the reference coordinate system.
            infrared_array = cv2.resize(
                np.asarray(infrared),
                dsize=(visible.width, visible.height),
                interpolation=cv2.INTER_LINEAR,
            )
            infrared = Image.fromarray(infrared_array)

        boxes = record["boxes"].clone()
        labels = record["labels"].clone()
        width, height = visible.size
        boxes = make_bounding_box(
            boxes,
            format=datapoints.BoundingBoxFormat.XYXY,
            spatial_size=(height, width),
        )
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([record["image_id"]], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64),
            "orig_size": torch.tensor([width, height], dtype=torch.int64),
            "size": torch.tensor([width, height], dtype=torch.int64),
        }

        if self._transforms is not None:
            # Keep the target dictionary in the conventional second position so
            # torchvision-v2 transforms such as SanitizeBoundingBox can find its
            # labels, while the nested image pair still shares every random
            # geometric transform parameter.
            (visible, infrared), target = self._transforms(
                (visible, infrared), target
            )

        if torch.is_tensor(visible):
            target["size"] = torch.tensor(
                [visible.shape[-1], visible.shape[-2]], dtype=torch.int64
            )
        return visible, infrared, target

    def extra_repr(self) -> str:
        return (
            f"data_yaml: {self.data_yaml}\n"
            f"split: {self.split}\n"
            f"visible images: {self.img_folder}\n"
            f"infrared images: {self.infrared_img_folder}\n"
            f"samples: {len(self)}"
        )
