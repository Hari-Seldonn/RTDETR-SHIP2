import torch

from src.solver.det_engine import _entropy_weight_records_from_batch
from src.nn.backbone.cmaff_global_input_entropy_ship import (
    CMAFFGlobalInputEntropyShip,
    GlobalInputEntropyReliability,
    PyramidFusionCMAFFGlobalInputEntropyShip,
)


def test_rgb_luminance_formula_and_global_shapes():
    visible = torch.zeros(2, 3, 4, 5)
    visible[:, 0] = 1.0
    infrared = torch.rand(2, 1, 4, 5)
    module = GlobalInputEntropyReliability(num_bins=8)

    luminance = module.rgb_to_luminance(visible)
    visible_weight, infrared_weight, visible_entropy, infrared_entropy = module(
        visible, infrared
    )

    assert torch.allclose(luminance, torch.full_like(luminance, 0.299))
    assert visible_weight.shape == (2, 1, 1, 1)
    assert infrared_weight.shape == (2, 1, 1, 1)
    assert visible_entropy.shape == (2,)
    assert infrared_entropy.shape == (2,)
    assert torch.allclose(visible_weight + infrared_weight, torch.ones_like(visible_weight))


def test_all_zero_infrared_uses_soft_calibrated_weight_without_hard_gate():
    torch.manual_seed(0)
    visible = torch.rand(3, 3, 16, 16)
    infrared = torch.zeros(3, 1, 16, 16)
    module = GlobalInputEntropyReliability(num_bins=32)

    visible_weight, infrared_weight, visible_entropy, infrared_entropy = module(
        visible, infrared
    )

    assert torch.all(infrared_entropy == 0.0)
    assert torch.all(visible_entropy > 0.0)
    assert torch.all(visible_weight > 0.0)
    assert torch.all(visible_weight < 1.0)
    assert torch.all(infrared_weight > 0.0)
    assert torch.all(infrared_weight < 1.0)
    assert torch.allclose(
        visible_weight + infrared_weight,
        torch.ones_like(visible_weight),
    )


def test_equal_visible_luminance_and_ir_produce_neutral_weight():
    torch.manual_seed(1)
    grayscale = torch.rand(2, 1, 8, 8)
    visible = grayscale.expand(-1, 3, -1, -1).clone()
    infrared = grayscale.clone()
    module = GlobalInputEntropyReliability(
        use_modality_calibration=False,
    )

    visible_weight, infrared_weight, visible_entropy, infrared_entropy = module(
        visible, infrared
    )

    assert torch.allclose(visible_entropy, infrared_entropy)
    assert torch.all(visible_weight == 0.5)
    assert torch.all(infrared_weight == 0.5)


def test_calibration_medians_produce_neutral_softmax_weights():
    module = GlobalInputEntropyReliability(
        visible_entropy_median=0.4663880616,
        visible_entropy_iqr=0.2988914773,
        infrared_entropy_median=0.7912458181,
        infrared_entropy_iqr=0.5481389984,
    )
    visible_entropy = torch.tensor([module.visible_entropy_median])
    infrared_entropy = torch.tensor([module.infrared_entropy_median])

    visible_weight, infrared_weight = module._reliability_weights(
        visible_entropy,
        infrared_entropy,
    )

    assert torch.allclose(visible_weight, torch.tensor([0.5]))
    assert torch.allclose(infrared_weight, torch.tensor([0.5]))


def test_calibrated_higher_signed_standardized_entropy_gets_more_weight():
    module = GlobalInputEntropyReliability()
    visible_entropy = torch.tensor([0.55794472])
    infrared_entropy = torch.tensor([0.83086157])

    visible_weight, infrared_weight = module._reliability_weights(
        visible_entropy,
        infrared_entropy,
    )

    assert visible_weight.item() > infrared_weight.item()
    assert torch.allclose(visible_weight + infrared_weight, torch.ones(1))


def test_calibrated_missing_examples_remain_soft_and_match_softmax_formula():
    module = GlobalInputEntropyReliability()
    visible_entropy = torch.tensor([0.0, 0.57403612])
    infrared_entropy = torch.tensor([0.82678550, 0.0])

    visible_weight, infrared_weight = module._reliability_weights(
        visible_entropy,
        infrared_entropy,
    )
    visible_deviation = (
        visible_entropy - module.visible_entropy_median
    ) / (module.visible_entropy_iqr + module.eps)
    infrared_deviation = (
        infrared_entropy - module.infrared_entropy_median
    ) / (module.infrared_entropy_iqr + module.eps)
    expected = torch.softmax(
        torch.stack(
            [
                visible_deviation,
                infrared_deviation,
            ],
            dim=1,
        ) / module.temperature,
        dim=1,
    )

    assert torch.allclose(visible_weight, expected[:, 0])
    assert torch.allclose(infrared_weight, expected[:, 1])
    assert torch.all((visible_weight > 0.0) & (visible_weight < 1.0))
    assert torch.all((infrared_weight > 0.0) & (infrared_weight < 1.0))


def test_reported_third_sample_prefers_visible_and_temperature_is_applied():
    visible_entropy = torch.tensor([0.7468])
    infrared_entropy = torch.tensor([0.7555])
    module = GlobalInputEntropyReliability(temperature=0.25)

    visible_weight, infrared_weight = module._reliability_weights(
        visible_entropy,
        infrared_entropy,
    )

    assert visible_weight.item() > infrared_weight.item()
    assert torch.allclose(visible_weight, torch.tensor([0.9823]), atol=1e-4)

    softer_module = GlobalInputEntropyReliability(temperature=1.0)
    softer_visible_weight, _ = softer_module._reliability_weights(
        visible_entropy,
        infrared_entropy,
    )
    assert 0.5 < softer_visible_weight.item() < visible_weight.item()


def test_pre_cmaff_global_weight_broadcasts_and_gradients_reach_both_features():
    torch.manual_seed(2)
    visible = torch.randn(2, 8, 6, 5, requires_grad=True)
    infrared = torch.randn(2, 8, 6, 5, requires_grad=True)
    visible_weight = torch.tensor([0.8, 0.3]).reshape(2, 1, 1, 1)
    infrared_weight = 1.0 - visible_weight
    fusion = PyramidFusionCMAFFGlobalInputEntropyShip(
        in_channels=(8,),
        reduction=4,
    )

    output = fusion(
        [visible],
        [infrared],
        visible_weight,
        infrared_weight,
    )[0]
    output.square().mean().backward()

    assert output.shape == visible.shape
    assert visible.grad is not None and torch.isfinite(visible.grad).all()
    assert infrared.grad is not None and torch.isfinite(infrared.grad).all()
    assert all(
        parameter.grad is not None
        for parameter in fusion.parameters()
        if parameter.requires_grad
    )


def test_single_scale_cmaff_matches_original_refined_feature_addition():
    torch.manual_seed(3)
    visible = torch.randn(2, 8, 6, 5)
    infrared = torch.randn_like(visible)
    cmaff = CMAFFGlobalInputEntropyShip(channels=8, reduction=4).eval()

    differential_attention = cmaff.differential_enhancive.channel_attention(
        visible, infrared
    )
    visible_common, infrared_common = cmaff.common_selective.modality_attention(
        visible, infrared
    )
    expected = visible * (1.0 + differential_attention + visible_common)
    expected = expected + infrared * (
        1.0 + differential_attention + infrared_common
    )
    actual = cmaff(visible, infrared)

    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_three_scales_share_one_global_weight_and_keep_shapes():
    torch.manual_seed(4)
    channels = (4, 8, 16)
    sizes = ((10, 12), (5, 6), (3, 4))
    visible_features = [
        torch.randn(2, channel, height, width)
        for channel, (height, width) in zip(channels, sizes)
    ]
    infrared_features = [torch.randn_like(feature) for feature in visible_features]
    visible_weight = torch.tensor([0.75, 0.25]).reshape(2, 1, 1, 1)
    infrared_weight = 1.0 - visible_weight
    fusion = PyramidFusionCMAFFGlobalInputEntropyShip(
        in_channels=channels,
        reduction=4,
    ).eval()

    outputs = fusion(
        visible_features,
        infrared_features,
        visible_weight,
        infrared_weight,
    )

    assert [output.shape for output in outputs] == [
        feature.shape for feature in visible_features
    ]
    expected_outputs = [
        cmaff(
            visible * (2.0 * visible_weight),
            infrared * (2.0 * infrared_weight),
        )
        for visible, infrared, cmaff in zip(
            visible_features,
            infrared_features,
            fusion.cmaff_blocks,
        )
    ]
    assert all(
        torch.allclose(output, expected)
        for output, expected in zip(outputs, expected_outputs)
    )


def test_neutral_weights_leave_all_three_cmaff_inputs_unchanged():
    torch.manual_seed(5)
    channels = (4, 8, 16)
    visible_features = [
        torch.randn(2, channel, 4, 4) for channel in channels
    ]
    infrared_features = [torch.randn_like(feature) for feature in visible_features]
    neutral = torch.full((2, 1, 1, 1), 0.5)
    fusion = PyramidFusionCMAFFGlobalInputEntropyShip(
        in_channels=channels,
        reduction=4,
    ).eval()

    actual = fusion(
        visible_features,
        infrared_features,
        neutral,
        neutral,
    )
    expected = [
        cmaff(visible, infrared)
        for visible, infrared, cmaff in zip(
            visible_features,
            infrared_features,
            fusion.cmaff_blocks,
        )
    ]
    disabled = fusion(visible_features, infrared_features)

    assert all(
        torch.allclose(actual_level, expected_level)
        for actual_level, expected_level in zip(actual, expected)
    )
    assert all(
        torch.allclose(disabled_level, expected_level)
        for disabled_level, expected_level in zip(disabled, expected)
    )


def test_entropy_weight_records_align_image_ids_and_zero_flags():
    visible = torch.rand(2, 3, 4, 5)
    infrared = torch.rand(2, 1, 4, 5)
    infrared[1].zero_()
    debug = {
        "visible_weight": torch.tensor([0.6, 0.9]).reshape(2, 1, 1, 1),
        "infrared_weight": torch.tensor([0.4, 0.1]).reshape(2, 1, 1, 1),
        "visible_entropy": torch.tensor([0.7, 0.8]),
        "infrared_entropy": torch.tensor([0.6, 0.0]),
    }
    targets = [
        {"image_id": torch.tensor([11])},
        {"image_id": torch.tensor([12])},
    ]

    records = _entropy_weight_records_from_batch(
        debug,
        (visible, infrared),
        targets,
    )

    assert [record["image_id"] for record in records] == [11, 12]
    assert records[0]["infrared_all_zero"] is False
    assert records[1]["infrared_all_zero"] is True
    assert records[1]["visible_all_zero"] is False
    assert abs(records[1]["visible_weight"] - 0.9) < 1e-6
