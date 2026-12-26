import numpy as np


def coin_minus_labor(
        coin_endowment, total_labor, labor_coefficient
):
    # https://en.wikipedia.org/wiki/Isoelastic_utility

    # disutility from labor
    util_l = total_labor * labor_coefficient

    # Net utility
    util = coin_endowment - util_l

    return util


def isoelastic_coin_minus_labor(
        coin_endowment, total_labor, isoelastic_eta, labor_coefficient
):

    # https://en.wikipedia.org/wiki/Isoelastic_utility
    assert 0 <= isoelastic_eta <= 1.0

    # Utility from coin endowment
    if isoelastic_eta == 1.0:  # dangerous
        util_c = np.log(np.maximum(1, coin_endowment))
    else:  # isoelastic_eta >= 0
        if np.all(coin_endowment >= 0):
            util_c = (coin_endowment ** (1 - isoelastic_eta) - 1) / (1 - isoelastic_eta)
        else:
            util_c = coin_endowment - 1

    # disutility from labor
    util_l = total_labor * labor_coefficient

    # Net utility
    util = util_c - util_l

    return util


def planner_strategy(coin_endowments, mobile_idx, remained_idx, mobile_coefficient):
    """Objective of the planner: equality * mean coin, reduced by uncovered emissions.

    mobile_idx: uncovered emissions per firm. remained_idx: certificates left.

    With mean coin >= 0 this is the objective of the thesis:
        equality * mean * exp(-c * uncovered)
    With mean coin < 0 that product has the wrong sign: more uncovered emissions
    and less equality would move it towards zero and so be rewarded. There both
    factors f are mirrored to 2 - f, so they make a loss worse. The two cases
    meet at 0.
    """
    coin = np.asarray(coin_endowments, dtype=float)
    mean = get_productivity(coin) / len(coin)
    factors = [get_equality(coin), np.exp(-mobile_coefficient * np.sum(mobile_idx))]
    if mean < 0:
        factors = [2 - f for f in factors]

    idx_overspent = min(0, remained_idx)  # certificates released beyond the budget
    return float(mean * factors[0] * factors[1] - 50.0 * idx_overspent ** 2)


def get_gini(endowments):
    """Inequality from 0 to 1. Debt counts as owning nothing: with negative
    values the Gini index leaves that range and can even change its sign."""
    endowments = np.maximum(np.asarray(endowments, dtype=float), 0)
    n_agents = len(endowments)

    # ((n-1)/n) is 0 for a single agent, which turned the division below
    # into a silent 0/0 NaN. There is no dispersion to measure with one
    # agent, so equality is 1.
    if n_agents < 2:
        return 0.0

    if n_agents < 30:  # Slower. Accurate for all n.
        diff_ij = np.abs(
            endowments.reshape((n_agents, 1)) - endowments.reshape((1, n_agents))
        )
        diff = np.sum(diff_ij)
        norm = 2 * n_agents * endowments.sum(axis=0)
        unscaled_gini = diff / (norm + 1e-10)
        gini = unscaled_gini / ((n_agents - 1) / n_agents)
        return gini

    # Much faster. Slightly overestimated for low n.
    s_endows = np.sort(endowments)
    return 1 - (2 / (n_agents + 1)) * np.sum(
        np.cumsum(s_endows) / (np.sum(s_endows) + 1e-10)
    )


def get_equality(endowments):

    return 1 - get_gini(endowments)


def get_productivity(coin_endowments):

    return np.sum(coin_endowments)

def planner_metrics(coin_endowments, mobile_idx, remained_idx, mobile_coefficient):
    return {
        "util": planner_strategy(coin_endowments, mobile_idx, remained_idx, mobile_coefficient),
        "prod": get_productivity(coin_endowments) / len(coin_endowments),
        "equality": get_equality(coin_endowments),
        "mobile_idx_used": mobile_idx,
    }
