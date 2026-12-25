"""One simulator, several versions: each version is a setting, not a branch."""
import numpy as np
import pytest

from rllib.config import load_run_config
from tests.helpers import REPO, env_config, idle_actions, make_env, run_episode

CONFIGS = REPO / "rllib" / "configs"


def version(name):
    cfg = load_run_config(CONFIGS / f"{name}.yaml")["env"]
    cfg["dense_log_frequency"] = None
    return cfg


def component(cfg, name):
    return next((c[name] for c in cfg["components"] if name in c), None)


def test_single_and_multi_agent_differ_only_where_intended():
    single, multi = version("single_agent"), version("multi_agent")
    assert (single["n_agents"], multi["n_agents"]) == (1, 5)
    assert component(single, "Carbon_auction") is None
    assert component(multi, "Carbon_auction") is not None
    budgets = [component(c, "CarbonRedistribution")["total_idx"] / c["n_agents"] for c in (single, multi)]
    assert budgets == [40, 40]
    for name in ("Carbon_component", "Gather"):
        assert component(single, name) == component(multi, name)


def test_every_firm_can_act_in_the_multi_agent_version():
    env = make_env(version("multi_agent"))
    run_episode(env)
    assert all(a.state["endogenous"]["Labor"] > 0 for a in env.world.agents)
    assert all(a.state["endogenous"]["Revenue"] > 0 for a in env.world.agents)


@pytest.mark.parametrize("banking, expected", [(False, 3), (True, 3 + 2 + 1)])
def test_banking_switch(banking, expected):
    cfg = env_config(planner_mode="inactive", years_predefined="flat", banking=banking)
    env = make_env(cfg)
    env.reset()
    for _ in range(env.period):
        env.step(idle_actions(env))
    env.world.agents[1].state["inventory"]["Carbon_idx"] = 2
    env.world.agents[1].state["escrow"]["Carbon_idx"] = 1  # offered for sale, unsold
    env.world.agents[2].state["inventory"]["Carbon_idx"] = -5
    env.step(idle_actions(env))
    assert env.world.agents[1].state["inventory"]["Carbon_idx"] == expected
    assert env.world.agents[2].state["inventory"]["Carbon_idx"] == 3  # debt not carried


def test_reward_switch():
    """Relative rewards are the step-to-step changes of the absolute ones."""
    rewards = {}
    for kind in ("relative", "absolute"):
        cfg = version("single_agent")
        cfg["reward_type"] = kind
        env = make_env(cfg)
        env.reset()
        start = env.curr_optimization_metric[env.world.agents[0].idx]
        series = []
        for t in range(60):
            actions = idle_actions(env)
            actions["0"] = 1  # build whenever possible
            _, r, _, _ = env.step(actions)
            series.append(r["0"])
        rewards[kind] = np.array(series)
    assert np.any(rewards["relative"] != 0)
    np.testing.assert_allclose(start + np.cumsum(rewards["relative"]), rewards["absolute"])


def test_mixed_firms():
    cfg = version("multi_agent")
    component(cfg, "Carbon_component")["firm_profiles"] = [[1.2, 1.6], [1.0, 1.4], [1.2, 1.2], [1.4, 1.2], [1.6, 1.0]]
    env = make_env(cfg)
    env.reset()
    assert [a.state["Manufacture_volume"] for a in env.world.agents] == [1.6, 1.4, 1.2, 1.2, 1.0]
    run_episode(env)
