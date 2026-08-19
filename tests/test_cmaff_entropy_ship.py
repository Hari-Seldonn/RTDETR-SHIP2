import torch

from src.nn.backbone.cmaff_ship import (
    CMAFFShip,
    ChannelEntropyReliability,
    PyramidFusionCMAFFShip,
)


def _reference_channel_entropy(visible, infrared, num_bins=32, eps=1e-8):
    """Slow B/C-loop implementation used only to verify the vectorized path."""
    batch_size, channels, _, _ = visible.shape
    visible_result = torch.empty(batch_size, channels, dtype=torch.float32)
    infrared_result = torch.empty_like(visible_result)
    max_entropy = torch.log2(torch.tensor(float(num_bins)))

    for batch_index in range(batch_size):
        for channel_index in range(channels):
            visible_channel = visible[batch_index, channel_index].float()
            infrared_channel = infrared[batch_index, channel_index].float()
            common_min = torch.minimum(visible_channel.min(), infrared_channel.min())
            common_max = torch.maximum(visible_channel.max(), infrared_channel.max())
            common_range = common_max - common_min

            entropies = []
            for channel in (visible_channel, infrared_channel):
                if common_range <= eps:
                    normalized = torch.zeros_like(channel)
                else:
                    normalized = ((channel - common_min) / common_range).clamp(0.0, 1.0)
                indices = torch.floor(normalized * num_bins).long().clamp(0, num_bins - 1)
                counts = torch.bincount(indices.flatten(), minlength=num_bins).float()
                probabilities = counts / channel.numel()
                entropy = -(probabilities * torch.log2(probabilities + eps)).sum()
                entropies.append((entropy / max_entropy).clamp(0.0, 1.0))

            visible_result[batch_index, channel_index] = entropies[0]
            infrared_result[batch_index, channel_index] = entropies[1]

    return visible_result, infrared_result


def test_channel_entropy_shapes_range_and_missing_modality_response():
    torch.manual_seed(0)
    visible = torch.rand(2, 4, 8, 8)
    infrared = torch.zeros_like(visible)
    estimator = ChannelEntropyReliability(
        num_bins=32,
        temperature=0.25,
        eps=1e-8,
    )

    visible_weight, infrared_weight, visible_entropy, infrared_entropy = estimator(
        visible, infrared
    )

    assert visible_weight.shape == (2, 4, 1, 1)
    assert infrared_weight.shape == (2, 4, 1, 1)
    assert visible_entropy.shape == (2, 4)
    assert infrared_entropy.shape == (2, 4)
    assert torch.allclose(visible_weight + infrared_weight, torch.ones_like(visible_weight))
    assert torch.all((0.0 <= visible_entropy) & (visible_entropy <= 1.0))
    assert torch.all((0.0 <= infrared_entropy) & (infrared_entropy <= 1.0))
    assert torch.all(infrared_entropy == 0.0)
    assert torch.all(visible_weight > 0.5)
    assert not visible_weight.requires_grad


def test_vectorized_entropy_matches_channel_loop_reference():
    torch.manual_seed(10)
    visible = torch.randn(2, 3, 5, 7)
    infrared = torch.randn_like(visible) * 0.4 + 0.2
    estimator = ChannelEntropyReliability(num_bins=8, temperature=0.25, eps=1e-8)

    _, _, visible_entropy, infrared_entropy = estimator(visible, infrared)
    expected_visible, expected_infrared = _reference_channel_entropy(
        visible, infrared, num_bins=8, eps=1e-8
    )

    assert torch.allclose(visible_entropy, expected_visible)
    assert torch.allclose(infrared_entropy, expected_infrared)


def test_constant_channels_are_stable_and_neutral():
    visible = torch.full((2, 3, 5, 7), 4.0)
    infrared = torch.full((2, 3, 5, 7), 4.0 + 1e-10)
    estimator = ChannelEntropyReliability()

    visible_weight, infrared_weight, visible_entropy, infrared_entropy = estimator(
        visible, infrared
    )

    assert torch.isfinite(visible_weight).all()
    assert torch.isfinite(infrared_weight).all()
    assert torch.isfinite(visible_entropy).all()
    assert torch.isfinite(infrared_entropy).all()
    assert torch.all(visible_entropy == 0.0)
    assert torch.all(infrared_entropy == 0.0)
    assert torch.all(visible_weight == 0.5)
    assert torch.all(infrared_weight == 0.5)


def test_disabled_mode_preserves_original_cmaff_path():
    torch.manual_seed(1)
    visible = torch.randn(2, 8, 6, 6)
    infrared = torch.randn_like(visible)
    cmaff = CMAFFShip(channels=8, reduction=4, use_entropy_reliability=False)

    expected = cmaff.differential_enhancive(
        visible, infrared
    ) + cmaff.common_selective(visible, infrared)
    actual = cmaff(visible, infrared)

    assert torch.equal(actual, expected)


def test_entropy_neutral_case_reduces_to_additive_refined_features():
    torch.manual_seed(2)
    visible = torch.randn(2, 8, 6, 6)
    infrared = visible.clone()
    cmaff = CMAFFShip(channels=8, reduction=4, use_entropy_reliability=True)

    fused, visible_weight, infrared_weight, visible_entropy, infrared_entropy = cmaff(
        visible, infrared, return_debug=True
    )
    differential_attention = cmaff.differential_enhancive.channel_attention(
        visible, infrared
    )
    visible_common_attention, infrared_common_attention = (
        cmaff.common_selective.modality_attention(visible, infrared)
    )
    visible_refined = visible * (
        1.0 + differential_attention + visible_common_attention
    )
    infrared_refined = infrared * (
        1.0 + differential_attention + infrared_common_attention
    )

    assert torch.allclose(visible_entropy, infrared_entropy)
    assert torch.all(visible_weight == 0.5)
    assert torch.all(infrared_weight == 0.5)
    assert torch.allclose(fused, visible_refined + infrared_refined)


def test_entropy_weights_do_not_detach_refined_features():
    torch.manual_seed(3)
    visible = torch.randn(2, 8, 6, 6, requires_grad=True)
    infrared = torch.randn(2, 8, 6, 6, requires_grad=True)
    cmaff = CMAFFShip(channels=8, reduction=4, use_entropy_reliability=True)

    loss = cmaff(visible, infrared).square().mean()
    loss.backward()

    assert visible.grad is not None and torch.isfinite(visible.grad).all()
    assert infrared.grad is not None and torch.isfinite(infrared.grad).all()
    trainable_grads = [
        parameter.grad for parameter in cmaff.parameters() if parameter.requires_grad
    ]
    assert trainable_grads
    assert all(gradient is not None for gradient in trainable_grads)
    assert all(torch.isfinite(gradient).all() for gradient in trainable_grads)


def test_three_scales_compute_independent_dynamic_shapes_and_debug_stats():
    torch.manual_seed(4)
    channels = (4, 8, 16)
    spatial_shapes = ((10, 12), (5, 6), (3, 4))
    visible_features = [
        torch.randn(2, channel, height, width, requires_grad=True)
        for channel, (height, width) in zip(channels, spatial_shapes)
    ]
    infrared_features = [
        torch.randn(2, channel, height, width, requires_grad=True)
        for channel, (height, width) in zip(channels, spatial_shapes)
    ]
    fusion = PyramidFusionCMAFFShip(
        in_channels=channels,
        reduction=4,
        use_entropy_reliability=True,
        entropy_num_bins=32,
        entropy_temperature=0.25,
        entropy_eps=1e-8,
        entropy_debug=True,
    )

    outputs = fusion(visible_features, infrared_features)

    assert [output.shape for output in outputs] == [
        feature.shape for feature in visible_features
    ]
    assert fusion.last_entropy_debug is not None
    assert len(fusion.last_entropy_debug) == 3
    for channel, record in zip(channels, fusion.last_entropy_debug):
        assert record["visible_weight"].shape == (2, channel, 1, 1)
        assert record["infrared_weight"].shape == (2, channel, 1, 1)
        assert record["visible_entropy"].shape == (2, channel)
        assert record["infrared_entropy"].shape == (2, channel)

    sum(output.mean() for output in outputs).backward()
    assert all(feature.grad is not None for feature in visible_features)
    assert all(feature.grad is not None for feature in infrared_features)


def test_entropy_estimator_preserves_half_weight_dtype():
    torch.manual_seed(5)
    visible = torch.rand(1, 4, 8, 8, dtype=torch.float16)
    infrared = torch.rand_like(visible)
    estimator = ChannelEntropyReliability()

    visible_weight, infrared_weight, visible_entropy, infrared_entropy = estimator(
        visible, infrared
    )

    assert visible_weight.dtype == torch.float16
    assert infrared_weight.dtype == torch.float16
    assert visible_entropy.dtype == torch.float32
    assert infrared_entropy.dtype == torch.float32
    assert torch.isfinite(visible_weight).all()
    assert torch.isfinite(infrared_weight).all()
