import numpy as np
from evaluate import best_threshold, ece, expected_cost, paired_bootstrap, wilson

Y, P = np.array([1, 1, 0, 0]), np.array([.9, .1, .8, .2])


def test_cost():
    assert expected_cost(Y, P, 0.5) == 150.0  # (1 FN x 5 + 1 FP x 1) / 4 x 100


def test_threshold_moves_with_cost():
    y, p = np.array([1, 0, 1, 0]), np.array([.9, .6, .4, .1])
    assert best_threshold(y, p, c_fn=10) <= 0.40
    assert best_threshold(y, p, c_fn=1, c_fp=10) > 0.60


def test_bootstrap_same_model_is_zero():
    assert paired_bootstrap(Y, P, .5, P, .5, np.arange(4)) == (0.0, 0.0, 0.0)


def test_bootstrap_worse_model_costs_more():
    y = np.tile([1, 0], 50)
    good, bad = y.astype(float), 1.0 - y
    diff, low, high = paired_bootstrap(y, good, .5, bad, .5, np.arange(100))
    assert diff == 300.0 and 0 < low <= diff <= high


def test_ece_perfect():
    assert ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0


def test_wilson_contains_rate():
    low, high = wilson(5, 50)
    assert 0 < low < 0.1 < high < 1
