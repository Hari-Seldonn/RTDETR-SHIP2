"""Compatibility helpers for torchvision 0.15 datapoints and newer tv_tensors."""

from types import SimpleNamespace

import torchvision


def disable_beta_transforms_warning():
    disable_warning = getattr(torchvision, "disable_beta_transforms_warning", None)
    if disable_warning is not None:
        disable_warning()


disable_beta_transforms_warning()


try:
    from torchvision import datapoints as datapoints

    _USES_TV_TENSORS = False
except ImportError:
    from torchvision import tv_tensors

    _USES_TV_TENSORS = True
    datapoints = SimpleNamespace(
        Image=tv_tensors.Image,
        Video=tv_tensors.Video,
        Mask=tv_tensors.Mask,
        BoundingBox=tv_tensors.BoundingBoxes,
        BoundingBoxFormat=tv_tensors.BoundingBoxFormat,
    )


def make_bounding_box(data, *, format, spatial_size):
    if _USES_TV_TENSORS:
        return datapoints.BoundingBox(
            data,
            format=format,
            canvas_size=spatial_size,
        )
    return datapoints.BoundingBox(
        data,
        format=format,
        spatial_size=spatial_size,
    )


def get_bounding_box_spatial_size(boxes):
    if _USES_TV_TENSORS:
        return boxes.canvas_size
    return boxes.spatial_size
