import math


def test_named_metric_definitions_distinguish_flat_and_missing_rank():
    from src.evaluation.metric_definitions import directional_accuracy, daily_rank_ic
    assert directional_accuracy([1, 0, -1], [1, -1, -1], event='nominal_sign') == 2/3
    assert directional_accuracy([1, 0, -1], [1, -1, -1], event='positive_excess') == 1
    assert math.isnan(daily_rank_ic([1, 2, 3], [2, 2, 2]))
