import importlib.util
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("top_two_stability", os.path.join(ROOT, "scripts", "top_two_stability.py"))
top_two_stability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(top_two_stability)


def test_clear_leaders_are_always_top_two():
    rng = np.random.default_rng(0)
    rows = rng.normal(0, 0.1, size=(200, 4)) + np.array([5.0, 4.0, 0.0, 0.0])
    shares, same, low, high = top_two_stability.top_two_shares(rows, np.zeros(4), n_boot=200)
    np.testing.assert_array_equal(shares, [1, 1, 0, 0])
    assert same == 1
    assert np.all(low <= rows.mean(axis=0)) and np.all(rows.mean(axis=0) <= high)


def test_tied_second_place_splits():
    # Axis 2 holds the values of axis 1 in another order, so the two have the same mean and neither
    # keeps the second place.
    rng = np.random.default_rng(1)
    second = rng.normal(0, 1, size=300)
    rows = np.column_stack([second + 10, second, rng.permutation(second)])
    shares, same, _, _ = top_two_stability.top_two_shares(rows, np.zeros(3), n_boot=500)
    assert shares[0] == 1
    assert 0.2 < shares[1] < 0.8 and 0.2 < shares[2] < 0.8
    assert np.isclose(shares.sum(), 2)
    assert same < 0.8


def test_null_mean_is_subtracted():
    rows = np.tile([1.0, 2.0, 3.0], (50, 1))
    shares, _, low, high = top_two_stability.top_two_shares(rows, np.array([0.0, 0.0, 5.0]), n_boot=10)
    np.testing.assert_array_equal(shares, [1, 1, 0])
    np.testing.assert_allclose(low, [1, 2, -2])
    np.testing.assert_allclose(high, [1, 2, -2])
