from types import SimpleNamespace

import numpy as np

from tools.eval_fixed_modality_seeds_ship import (
    METRIC_NAMES,
    coco_bbox_stats_from_eval,
    parse_dropout_summary,
    resolve_eval_entrypoint,
    summarize_runs,
)


def test_coco_bbox_stats_from_full_precision_arrays():
    params = SimpleNamespace(
        iouThrs=np.array([0.50, 0.75]),
        areaRngLbl=["all", "small", "medium", "large"],
        maxDets=[1, 10, 100],
    )
    eval_data = {
        "params": params,
        "precision": np.full((2, 3, 1, 4, 3), 0.5, dtype=np.float64),
        "recall": np.full((2, 1, 4, 3), 0.4, dtype=np.float64),
    }

    stats = coco_bbox_stats_from_eval(eval_data)

    assert tuple(stats) == METRIC_NAMES
    assert all(stats[name] == 0.5 for name in METRIC_NAMES[:6])
    assert all(stats[name] == 0.4 for name in METRIC_NAMES[6:])


def test_parse_dropout_summary_uses_last_distributed_copy():
    output = """
Evaluation modality dropout summary: missing=24/100 (0.2400), visible_missing=24, infrared_missing=0
Evaluation modality dropout summary: missing=25/100 (0.2500), visible_missing=25, infrared_missing=0
"""

    parsed = parse_dropout_summary(output)

    assert parsed == {
        "missing_samples": 25,
        "total_samples": 100,
        "actual_ratio": 0.25,
        "visible_missing_samples": 25,
        "infrared_missing_samples": 0,
    }


def test_summarize_runs_uses_sample_standard_deviation():
    runs = []
    for seed, ap in zip((2026, 2027, 2028, 2029, 2030), (0.1, 0.2, 0.3, 0.4, 0.5)):
        metrics = {name: ap for name in METRIC_NAMES}
        runs.append(
            {
                "modality": "visible",
                "target_ratio": 0.25,
                "seed": seed,
                "actual_ratio": 0.25,
                "metrics": metrics,
            }
        )

    summaries = summarize_runs(runs)

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["runs"] == 5
    assert summary["metrics"]["AP"]["mean"] == 0.3
    assert np.isclose(summary["metrics"]["AP"]["std"], np.std([0.1, 0.2, 0.3, 0.4, 0.5], ddof=1))


def test_entrypoint_is_selected_from_model_name():
    old_entrypoint = resolve_eval_entrypoint("RTDETRCMAFFShip")
    global_entrypoint = resolve_eval_entrypoint(
        "RTDETRCMAFFGlobalInputEntropyShip"
    )

    assert old_entrypoint.name == "train_cmaff_ship.py"
    assert global_entrypoint.name == "train_cmaff_global_input_entropy_ship.py"
