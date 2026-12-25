"""Evaluation must charge the full labour cost, not whatever warm-up has reached."""
import math

import yaml

from rllib.DP.DynamicProgram import DPImpl, State
from rllib.evaluation import evaluation_env_config
from tests.helpers import REPO, env_config, make_env, run_episode


def test_training_env_still_warms_up_across_episodes():
    env = make_env(env_config())
    assert env.energy_weight == 0
    run_episode(env)
    assert 0 < env.energy_weight < 1


def test_evaluation_env_charges_full_cost_from_the_first_step():
    train = {"env_config_dict": env_config(), "num_envs_per_worker": 1}
    env = make_env(evaluation_env_config(train)["env_config_dict"])
    assert env.energy_weight == 1
    run_episode(env)
    assert env.energy_weight == 1


def test_evaluation_config_does_not_alter_the_training_config():
    train = {"env_config_dict": env_config()}
    evaluation_env_config(train)
    assert train["env_config_dict"]["energy_warmup_constant"] == 10000


def test_dp_supports_the_same_no_warmup_setting():
    cfg = yaml.safe_load((REPO / "rllib/DP/config.yaml").read_text())
    cfg["env"]["energy_warmup_constant"] = 0
    s = State(1.0, 0.0, 0, 0, 3.0, (0, 0), 0.0, 0, 0)
    assert math.isclose(DPImpl(cfg).utility(s), -3 * cfg["env"]["energy_cost"])
