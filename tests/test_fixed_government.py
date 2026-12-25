"""A government with a fixed schedule must regulate every firm, every year."""
import numpy as np
import pytest

from tests.helpers import env_config, idle_actions, make_env, yearly_certificates


def fixed(**kw):
    return env_config(planner_mode="inactive", **kw)


def test_flat_schedule_supplies_every_firm_equally():
    # 200 certificates, 10% a year, 90% of it to firms, 5 firms -> 3.6 each
    years = yearly_certificates(make_env(fixed(years_predefined="flat")))
    assert all(len(set(firms)) == 1 for firms in years)
    assert {firms[0] for firms in years} == {3, 4}


@pytest.mark.parametrize("schedule", ["flat", "decreasing", "convex"])
def test_every_schedule_releases_the_same_total(schedule):
    env = make_env(fixed(years_predefined=schedule))
    assert np.sum(yearly_certificates(env)) == 180
    assert env.world.planner.state["remained_idx"] == 0


def test_decreasing_schedule_tightens_the_cap():
    totals = [sum(y) for y in yearly_certificates(make_env(fixed(years_predefined="decreasing")))]
    assert sum(totals[:5]) > sum(totals[5:]) and totals[0] > totals[-1] > 0


def test_grandfathering_is_unequal_and_reaches_every_firm():
    env = make_env(fixed(years_predefined="flat", agents_predefined="grandfathering_e"))
    assert sorted(yearly_certificates(env)[0], reverse=True) == [5, 4, 3, 2, 2]


def test_grandfathering_favours_last_years_largest_emitter():
    env = make_env(fixed(years_predefined="flat", agents_predefined="grandfathering_e"))
    env.reset()
    for _ in range(env.period):
        env.step(idle_actions(env))
    env.world.agents[3].state["Last_emission"] = 9.0
    env.step(idle_actions(env))
    given = [a.state["Startidx"] for a in env.world.agents]
    assert given[3] == max(given) and given.count(max(given)) == 1


def test_explicit_table_is_per_firm():
    table = [[7, 5], [9, 5], [9, 5], [10, 4], [1, 1]] * 2
    env = make_env(fixed(years_predefined="table", alloc_arr=table))
    assert yearly_certificates(env) == [[row[0]] * 5 for row in table]


def test_schedule_shorter_than_the_episode_is_rejected_up_front():
    with pytest.raises(ValueError, match="years"):
        make_env(fixed(years_predefined="table", alloc_arr=[[7, 5]]))


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError, match="years_predefined"):
        make_env(fixed(years_predefined="flta"))
    with pytest.raises(ValueError, match="agents_predefined"):
        make_env(fixed(years_predefined="flat", agents_predefined="nope"))


def test_released_certificates_leave_the_budget():
    env = make_env(fixed(years_predefined="flat"))
    env.reset()
    env.step(idle_actions(env))
    assert env.world.planner.state["remained_idx"] == 200 - (2 + 5 * 3)


def test_shortfall_is_punished_and_counted_once_in_every_year():
    env = make_env(fixed(years_predefined="flat", fixed_punishment=30))
    env.reset()
    for t in range(1, env.episode_length + 1):
        if t % env.period == 0:
            env.world.agents[2].state["inventory"]["Carbon_idx"] = -1.0
        env.step(idle_actions(env))
    assert env.world.planner.state["settlement_idx"].tolist() == [0, 0, 10, 0, 0]
    assert env.world.agents[2].state["inventory"]["Coin"] == 20 - 10 * 30


def test_production_in_the_last_step_of_a_year_is_punished():
    env = make_env(fixed(years_predefined="flat", fixed_punishment=30))
    env.reset()
    for _ in range(env.period - 1):
        env.step(idle_actions(env))
    firm = env.world.agents[0].state
    firm["inventory"]["Carbon_idx"] = 0
    actions = idle_actions(env)
    actions["0"] = 1  # build without a certificate
    env.step(actions)
    assert firm["Build"] == 1 and firm["Cum_Punishment"] == 30


def test_log_keeps_each_years_allocation():
    env = make_env(fixed(years_predefined="decreasing"))
    yearly_certificates(env)
    log = env.get_component("CarbonRedistribution").get_dense_log()
    totals = [sum(e["mobile_idx"]) for e in log if e and "mobile_idx" in e]
    assert len(totals) == 10 and totals[0] > totals[-1]
