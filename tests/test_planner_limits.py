"""The planner must not be able to exceed the yearly limit or the total budget."""
import numpy as np

from tests.helpers import env_config, idle_actions, make_env


def heads(env, obs):
    return np.split(np.asarray(obs["p"]["action_mask"]), np.cumsum(env.world.planner.action_spaces)[:-1])


def test_yearly_release_stops_at_the_limit():
    env = make_env(env_config(max_year_percent=25))
    release = heads(env, env.reset())[env.n_agents]
    assert np.flatnonzero(release).tolist() == list(range(26))  # 0% to 25%


def test_greedy_planner_cannot_overspend():
    env = make_env(env_config(max_year_percent=33))
    obs, left = env.reset(), []
    for _ in range(env.episode_length):
        actions = idle_actions(env)
        actions["p"] = [int(np.flatnonzero(h)[-1]) for h in heads(env, obs)]
        obs, *_ = env.step(actions)
        left.append(env.world.planner.state["remained_idx"])
    assert min(left) >= 0
