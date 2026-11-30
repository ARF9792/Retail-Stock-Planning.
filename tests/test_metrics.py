import numpy as np

from src.metrics import nonnegative, normalized_stocking_cost, wape


def test_nonnegative_clips_forecasts():
    assert np.array_equal(nonnegative(np.array([-2, 1, 3])), np.array([0, 1, 3]))


def test_wape_known_example():
    actual = np.array([10.0, 20.0])
    predicted = np.array([8.0, 25.0])
    assert np.isclose(wape(actual, predicted), 7 / 30)


def test_normalized_stocking_cost_known_example():
    actual = np.array([10.0, 20.0])
    stock = np.array([8.0, 25.0])
    # 2 shortage units * 2 + 5 excess units * 1, normalised by 30 actual units.
    assert np.isclose(normalized_stocking_cost(actual, stock), 9 / 30)
