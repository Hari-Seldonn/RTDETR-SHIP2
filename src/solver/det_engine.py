"""
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/engine.py

by lyuwenyu
"""

import math
import os
import sys
import pathlib
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torch.amp 

from src.data import CocoEvaluator
from src.misc import (MetricLogger, SmoothedValue, reduce_dict)
from src.misc import dist

from .modal_dropout_ship import EvalModalDropoutShip, TrainModalDropoutShip


def _entropy_weight_records_from_batch(
    debug: Dict[str, torch.Tensor],
    samples,
    targets,
) -> List[Dict]:
    """Convert one debug batch into CPU records aligned by image_id."""
    required = (
        "visible_weight",
        "infrared_weight",
        "visible_entropy",
        "infrared_entropy",
    )
    missing_keys = [key for key in required if key not in debug]
    if missing_keys:
        raise RuntimeError(
            "Entropy debug output is missing keys: " + ", ".join(missing_keys)
        )
    if not isinstance(samples, (tuple, list)) or len(samples) != 2:
        raise TypeError("Entropy-weight output requires paired RGB/IR samples.")

    visible, infrared = samples
    batch_size = visible.shape[0]
    if infrared.shape[0] != batch_size or len(targets) != batch_size:
        raise RuntimeError("Entropy debug tensors and evaluation targets are misaligned.")

    visible_weight = debug["visible_weight"].detach().float().reshape(-1).cpu()
    infrared_weight = debug["infrared_weight"].detach().float().reshape(-1).cpu()
    visible_entropy = debug["visible_entropy"].detach().float().reshape(-1).cpu()
    infrared_entropy = debug["infrared_entropy"].detach().float().reshape(-1).cpu()
    tensors = (
        visible_weight,
        infrared_weight,
        visible_entropy,
        infrared_entropy,
    )
    if any(tensor.numel() != batch_size for tensor in tensors):
        raise RuntimeError(
            "Global input entropy debug values must contain one scalar per sample."
        )

    # 中文注释：模态置零发生在模型前向之前；这里检查的正是实际送入模型的
    # batch，因此 all_zero 能确认该样本在本次评估中是否被完整置零。
    visible_all_zero = (
        visible.detach().float().abs().reshape(batch_size, -1).amax(dim=1) == 0
    ).cpu()
    infrared_all_zero = (
        infrared.detach().float().abs().reshape(batch_size, -1).amax(dim=1) == 0
    ).cpu()

    records = []
    for index, target in enumerate(targets):
        records.append(
            {
                "image_id": int(target["image_id"].item()),
                "visible_entropy": float(visible_entropy[index].item()),
                "infrared_entropy": float(infrared_entropy[index].item()),
                "visible_weight": float(visible_weight[index].item()),
                "infrared_weight": float(infrared_weight[index].item()),
                "visible_all_zero": bool(visible_all_zero[index].item()),
                "infrared_all_zero": bool(infrared_all_zero[index].item()),
            }
        )
    return records


def _dataset_pair_names(data_loader) -> Dict[int, Dict[str, str]]:
    """Return optional visible/IR file names for the paired ship dataset."""
    records = getattr(data_loader.dataset, "_records", None)
    if records is None:
        return {}
    return {
        int(record["image_id"]): {
            "visible_file": Path(record["visible_path"]).name,
            "infrared_file": Path(record["infrared_path"]).name,
        }
        for record in records
    }


def _print_entropy_weight_records(records, pair_names) -> None:
    """Print one stable, parseable line for each paired evaluation sample."""
    print(
        "Input entropy reliability weights "
        "(H_RGB, H_IR, W_RGB, W_IR; one shared weight pair for P3/P4/P5):"
    )
    for record in records:
        names = pair_names.get(record["image_id"], {})
        print(
            "EntropyWeight: "
            f"image_id={record['image_id']}, "
            f"visible_file={names.get('visible_file', '-')}, "
            f"infrared_file={names.get('infrared_file', '-')}, "
            f"H_RGB={record['visible_entropy']:.8f}, "
            f"H_IR={record['infrared_entropy']:.8f}, "
            f"W_RGB={record['visible_weight']:.8f}, "
            f"W_IR={record['infrared_weight']:.8f}, "
            f"RGB_all_zero={int(record['visible_all_zero'])}, "
            f"IR_all_zero={int(record['infrared_all_zero'])}"
        )

    if records:
        count = float(len(records))
        mean_rgb = sum(record["visible_weight"] for record in records) / count
        mean_ir = sum(record["infrared_weight"] for record in records) / count
        print(
            "EntropyWeight summary: "
            f"samples={len(records)}, mean_W_RGB={mean_rgb:.8f}, "
            f"mean_W_IR={mean_ir:.8f}"
        )


def _move_samples_to_device(samples, device):
    """Move either a single image batch or a nested modality pair to a device."""
    if torch.is_tensor(samples):
        return samples.to(device)
    if isinstance(samples, tuple):
        return tuple(_move_samples_to_device(sample, device) for sample in samples)
    if isinstance(samples, list):
        return [_move_samples_to_device(sample, device) for sample in samples]
    raise TypeError(f"Unsupported sample container: {type(samples).__name__}")


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = kwargs.get('print_freq', 10)
    
    ema = kwargs.get('ema', None)
    scaler = kwargs.get('scaler', None)
    train_modal_dropout = TrainModalDropoutShip(
        kwargs.get('train_modal_dropout', None),
        dataset_ids=getattr(data_loader.dataset, 'ids', None),
        epoch=epoch,
    )
    if train_modal_dropout.enabled and dist.is_main_process():
        planned = train_modal_dropout.planned_counts
        print(
            "Training modality dropout plan: "
            f"epoch={epoch}, total={planned['total']}, "
            f"visible_missing={planned['visible_missing']}, "
            f"infrared_missing={planned['infrared_missing']}, "
            f"complete={planned['complete']}"
        )

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = _move_samples_to_device(samples, device)
        # 中文注释：增强完成后、模型输入熵计算前，将指定模态整幅置零。
        samples = train_modal_dropout(samples, targets)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets)
            
            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets)

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets)
            loss_dict = criterion(outputs, targets)
            
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()
        
        # ema 
        if ema is not None:
            ema.update(model)

        loss_dict_reduced = reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if train_modal_dropout.enabled:
        dropout_counts = train_modal_dropout.count_tensor(device)
        if dist.is_dist_available_and_initialized():
            torch.distributed.all_reduce(dropout_counts)
        total, visible_missing, infrared_missing = dropout_counts.tolist()
        complete = total - visible_missing - infrared_missing
        if dist.is_main_process():
            print(
                "Training modality dropout observed: "
                f"total={total}, visible_missing={visible_missing}, "
                f"infrared_missing={infrared_missing}, complete={complete}"
            )
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}



@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    postprocessors,
    data_loader,
    base_ds,
    device,
    output_dir,
    eval_modal_dropout=None,
    print_entropy_weights=False,
):
    model.eval()
    criterion.eval()

    entropy_debug_model = dist.de_parallel(model)
    previous_entropy_debug = None
    entropy_weight_records = []
    if print_entropy_weights:
        if not hasattr(entropy_debug_model, "entropy_debug") or not hasattr(
            entropy_debug_model, "last_input_entropy_debug"
        ):
            raise RuntimeError(
                "Sample-wise entropy-weight output requires "
                "RTDETRCMAFFGlobalInputEntropyShip. Check the evaluation entrypoint/config."
            )
        if not getattr(
            entropy_debug_model, "use_input_entropy_reliability", False
        ):
            raise RuntimeError(
                "Cannot print entropy weights because input entropy reliability is disabled."
            )
        # 中文注释：只在本次验证期间临时打开模型的熵调试缓存，不改变 checkpoint，
        # 也不改变熵权重或融合计算本身。
        previous_entropy_debug = entropy_debug_model.entropy_debug
        entropy_debug_model.entropy_debug = True

    # 中文注释：该模块只在评估前向中生效，不修改数据集文件，也不影响训练批次。
    modal_dropout = EvalModalDropoutShip(
        eval_modal_dropout,
        rank=dist.get_rank(),
    )
    if modal_dropout.enabled:
        print(
            "Evaluation modality dropout enabled: "
            f"modality={modal_dropout.mode}, ratio={modal_dropout.ratio:.4f}"
        )

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    iou_types = postprocessors.iou_types
    coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    # if 'panoptic' in postprocessors.keys():
    #     panoptic_evaluator = PanopticEvaluator(
    #         data_loader.dataset.ann_file,
    #         data_loader.dataset.ann_folder,
    #         output_dir=os.path.join(output_dir, "panoptic_eval"),
    #     )

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = _move_samples_to_device(samples, device)
        # 中文注释：按样本随机置零指定模态；每个批次都会重新抽样。
        samples = modal_dropout(samples)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # with torch.autocast(device_type=str(device)):
        #     outputs = model(samples)

        outputs = model(samples)

        if print_entropy_weights:
            debug = entropy_debug_model.last_input_entropy_debug
            if debug is None:
                raise RuntimeError(
                    "The global-input-entropy model did not expose debug weights."
                )
            entropy_weight_records.extend(
                _entropy_weight_records_from_batch(debug, samples, targets)
            )

        # loss_dict = criterion(outputs, targets)
        # weight_dict = criterion.weight_dict
        # # reduce losses over all GPUs for logging purposes
        # loss_dict_reduced = reduce_dict(loss_dict)
        # loss_dict_reduced_scaled = {k: v * weight_dict[k]
        #                             for k, v in loss_dict_reduced.items() if k in weight_dict}
        # loss_dict_reduced_unscaled = {f'{k}_unscaled': v
        #                               for k, v in loss_dict_reduced.items()}
        # metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
        #                      **loss_dict_reduced_scaled,
        #                      **loss_dict_reduced_unscaled)
        # metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)        
        results = postprocessors(outputs, orig_target_sizes)
        # results = postprocessors(outputs, targets)

        # if 'segm' in postprocessors.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        # if panoptic_evaluator is not None:
        #     res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
        #     for i, target in enumerate(targets):
        #         image_id = target["image_id"].item()
        #         file_name = f"{image_id:012d}.png"
        #         res_pano[i]["image_id"] = image_id
        #         res_pano[i]["file_name"] = file_name
        #     panoptic_evaluator.update(res_pano)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    if modal_dropout.enabled:
        dropout_counts = modal_dropout.count_tensor(device)
        if dist.is_dist_available_and_initialized():
            torch.distributed.all_reduce(dropout_counts)

        total, missing, visible_missing, infrared_missing = dropout_counts.tolist()
        actual_ratio = missing / total if total else 0.0
        print(
            "Evaluation modality dropout summary: "
            f"missing={missing}/{total} ({actual_ratio:.4f}), "
            f"visible_missing={visible_missing}, "
            f"infrared_missing={infrared_missing}"
        )

    if print_entropy_weights:
        entropy_debug_model.entropy_debug = previous_entropy_debug
        gathered_records = dist.all_gather(entropy_weight_records)
        if dist.is_main_process():
            # DistributedSampler may pad its last batch.  Deduplicate padded
            # samples by image_id and print in deterministic dataset order.
            unique_records = {}
            for rank_records in gathered_records:
                for record in rank_records:
                    unique_records.setdefault(record["image_id"], record)
            ordered_records = [
                unique_records[image_id]
                for image_id in sorted(unique_records)
            ]
            _print_entropy_weight_records(
                ordered_records,
                _dataset_pair_names(data_loader),
            )

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    # panoptic_res = None
    # if panoptic_evaluator is not None:
    #     panoptic_res = panoptic_evaluator.summarize()
    
    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
            
    # if panoptic_res is not None:
    #     stats['PQ_all'] = panoptic_res["All"]
    #     stats['PQ_th'] = panoptic_res["Things"]
    #     stats['PQ_st'] = panoptic_res["Stuff"]

    return stats, coco_evaluator
