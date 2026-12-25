"""Every shipped experiment must run a whole episode, not just construct."""
import pytest

from tests.helpers import EXPERIMENTS, env_config, make_env, run_episode


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_runs_a_full_episode(name):
    env = make_env(env_config(name))
    assert run_episode(env) == env.episode_length
