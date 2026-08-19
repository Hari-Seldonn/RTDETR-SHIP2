import torch

from src.nn.backbone.cmaff_global_input_entropy_ship import (
    GlobalInputEntropyReliability,
)
from src.solver.modal_dropout_ship import TrainModalDropoutShip


def _config(**overrides):
    config = {
        "enabled": True,
        "visible_missing_ratio": 0.10,
        "infrared_missing_ratio": 0.10,
        "seed": 2026,
    }
    config.update(overrides)
    return config


def _targets(image_ids):
    return [
        {"image_id": torch.tensor([image_id], dtype=torch.int64)}
        for image_id in image_ids
    ]


def test_epoch_plan_has_exact_disjoint_10_10_80_split():
    image_ids = list(range(1, 101))
    policy = TrainModalDropoutShip(_config(), image_ids, epoch=0)

    assert policy.planned_counts == {
        "total": 100,
        "visible_missing": 10,
        "infrared_missing": 10,
        "complete": 80,
    }
    assert policy.visible_missing_ids.isdisjoint(policy.infrared_missing_ids)

    ship_policy = TrainModalDropoutShip(
        _config(), list(range(1, 5941)), epoch=0
    )
    assert ship_policy.planned_counts == {
        "total": 5940,
        "visible_missing": 594,
        "infrared_missing": 594,
        "complete": 4752,
    }

    repeated = TrainModalDropoutShip(_config(), image_ids, epoch=0)
    assert repeated.visible_missing_ids == policy.visible_missing_ids
    assert repeated.infrared_missing_ids == policy.infrared_missing_ids

    next_epoch = TrainModalDropoutShip(_config(), image_ids, epoch=1)
    assert (
        next_epoch.visible_missing_ids != policy.visible_missing_ids
        or next_epoch.infrared_missing_ids != policy.infrared_missing_ids
    )


def test_training_dropout_zeros_pixels_before_entropy_and_never_drops_both():
    torch.manual_seed(0)
    image_ids = list(range(1, 101))
    visible = torch.rand(100, 3, 8, 8)
    infrared = torch.rand(100, 1, 8, 8)
    original_visible = visible.clone()
    original_infrared = infrared.clone()
    policy = TrainModalDropoutShip(_config(), image_ids, epoch=3)

    dropped_visible, dropped_infrared = policy(
        (visible, infrared),
        _targets(image_ids),
    )

    visible_zero = dropped_visible.abs().reshape(100, -1).amax(dim=1) == 0
    infrared_zero = dropped_infrared.abs().reshape(100, -1).amax(dim=1) == 0
    complete = ~(visible_zero | infrared_zero)
    assert int(visible_zero.sum()) == 10
    assert int(infrared_zero.sum()) == 10
    assert int(complete.sum()) == 80
    assert not torch.any(visible_zero & infrared_zero)
    assert torch.equal(dropped_visible[~visible_zero], original_visible[~visible_zero])
    assert torch.equal(
        dropped_infrared[~infrared_zero], original_infrared[~infrared_zero]
    )

    estimator = GlobalInputEntropyReliability(num_bins=8)
    _, _, visible_entropy, infrared_entropy = estimator(
        dropped_visible,
        dropped_infrared,
    )
    assert torch.all(visible_entropy[visible_zero] == 0)
    assert torch.all(infrared_entropy[infrared_zero] == 0)
    assert torch.all(visible_entropy[~visible_zero] > 0)
    assert torch.all(infrared_entropy[~infrared_zero] > 0)
    assert policy.total_samples == 100
    assert policy.visible_missing_samples == 10
    assert policy.infrared_missing_samples == 10


def test_disabled_training_dropout_leaves_samples_unchanged_without_dataset_ids():
    policy = TrainModalDropoutShip({"enabled": False}, dataset_ids=None, epoch=0)
    samples = (torch.rand(2, 3, 4, 4), torch.rand(2, 1, 4, 4))

    output = policy(samples, _targets([1, 2]))

    assert output is samples


def test_training_dropout_rejects_overlapping_requested_ratios():
    try:
        TrainModalDropoutShip(
            _config(visible_missing_ratio=0.60, infrared_missing_ratio=0.50),
            dataset_ids=list(range(10)),
            epoch=0,
        )
    except ValueError as error:
        assert "must not exceed 1" in str(error)
    else:
        raise AssertionError("Expected invalid training modality ratios to fail.")
