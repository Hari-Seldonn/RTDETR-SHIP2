import math

from tools.collect_global_input_entropy_stats_ship import _distribution_summary


def test_distribution_summary_reports_median_quartiles_and_iqr():
    stats = _distribution_summary([0.0, 1.0, 2.0, 3.0])

    assert stats["count"] == 4
    assert stats["minimum"] == 0.0
    assert stats["q1"] == 0.75
    assert stats["median"] == 1.5
    assert stats["q3"] == 2.25
    assert stats["iqr"] == 1.5
    assert stats["maximum"] == 3.0
    assert stats["mean"] == 1.5
    assert math.isclose(stats["std"], math.sqrt(1.25))
