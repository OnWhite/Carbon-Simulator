"""The penalty is either fixed or chosen by the planner, and the mask says which."""
import numpy as np
import pytest

from tests.helpers import env_config, idle_actions, make_env


def penalty_mask(env, obs):
    sizes = np.atleast_1d(env.world.planner.action_spaces)
    return np.asarray(obs["p"]["action_mask"])[-sizes[-1]:]


def test_fixed_penalty_offers_the_planner_no_choice():
    env = make_env(env_config(fixed_punishment=30))
    assert np.flatnonzero(penalty_mask(env, env.reset())).tolist() == [0]
    assert env.world.planner.state["punishment"] == 30


@pytest.mark.parametrize("unset", [None, 0])
def test_learned_penalty_follows_the_planner(unset):
    env = make_env(env_config(fixed_punishment=unset))
    allowed = np.flatnonzero(penalty_mask(env, env.reset()))
    assert allowed.tolist() == list(range(101))
    actions = idle_actions(env)
    actions["p"][-1] = 12
    env.step(actions)
    assert env.world.planner.state["punishment"] == 12
