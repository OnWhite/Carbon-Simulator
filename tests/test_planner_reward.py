"""The planner must never gain from uncovered emissions or inequality."""
import numpy as np
import pytest

from Carbon_simulator.foundation.scenarios.utils.rewards import get_equality, planner_strategy

C = 0.2


def reward(coin, uncovered=0.0, left=10):
    return planner_strategy(np.array(coin, dtype=float), [uncovered], left, C)


def test_unchanged_from_the_thesis_without_debt():
    rng = np.random.default_rng(0)
    for _ in range(200):
        coin, x = rng.uniform(0, 100, 5), rng.uniform(0, 10)
        gini = np.abs(coin[:, None] - coin[None]).sum() / (2 * 5 * coin.sum()) / (4 / 5)
        assert reward(coin, x) == pytest.approx((1 - gini) * coin.mean() * np.exp(-C * x))


def test_uncovered_emissions_never_pay():
    rng = np.random.default_rng(1)
    for _ in range(500):
        coin = rng.uniform(-200, 200, rng.choice([1, 5]))
        assert reward(coin, 0) > reward(coin, 1) > reward(coin, 5)


@pytest.mark.parametrize("equal, unequal", [([50] * 5, [250, 0, 0, 0, 0]), ([-50] * 5, [100, 0, 0, 0, -350])])
def test_equality_pays_with_and_without_debt(equal, unequal):
    assert sum(equal) == sum(unequal)
    assert reward(equal, 1) > reward(unequal, 1)


def test_more_money_is_better_across_zero():
    values = [reward([m] * 5, 2) for m in (-100, -1, -0.01, 0, 0.01, 1, 100)]
    assert values == sorted(values) and values[3] == 0


def test_equality_stays_in_range():
    rng = np.random.default_rng(2)
    assert all(0 <= get_equality(rng.uniform(-200, 100, 5)) <= 1 for _ in range(500))


def test_single_firm_and_overspent_budget():
    assert reward([40]) == 40
    assert reward([40], left=-2) == 40 - 200
