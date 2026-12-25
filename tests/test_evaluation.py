import json

import numpy as np
import pytest

from rllib.compare import load_group, table
from rllib.evaluation import eval_seeds, evaluation_env_config, play_episode
from rllib.stats import difference, interval
from tests.helpers import env_config, idle_actions, make_env, random_actions


def evaluation_env(**kw):
    return make_env(evaluation_env_config({"env_config_dict": env_config(**kw)})["env_config_dict"])


def random_policy(env):
    rng = np.random.default_rng(0)
    return lambda obs, first: random_actions(env, obs, rng)


def test_same_seed_same_outcome():
    results = []
    for _ in range(2):
        env = evaluation_env()
        results.append(play_episode(env, random_policy(env), eval_seeds(1)[0]))
    assert results[0] == results[1]
    assert results[0]["output"] > 0 and results[0]["trades"] > 0


def test_idle_firms_produce_and_emit_nothing():
    env = evaluation_env(planner_mode="inactive", years_predefined="flat")
    r = play_episode(env, lambda obs, first: idle_actions(env), eval_seeds(1)[0])
    assert r["output"] == r["emissions"] == r["penalties"] == r["uncovered_emissions"] == 0
    assert r["certificates_issued"] == 180 and r["coin_per_firm"] == 20 and r["equality"] == 1


def test_uncovered_emissions_match_the_penalties():
    env = evaluation_env(planner_mode="inactive", years_predefined="flat")
    r = play_episode(env, random_policy(env), eval_seeds(1)[0])
    assert r["uncovered_emissions"] > 0
    assert r["penalties"] == pytest.approx(30 * r["uncovered_emissions"])


def test_eval_seeds_cannot_be_training_seeds():
    assert min(eval_seeds(100)) > (2 ** 16) * 1000 + 100_000


def test_interval_matches_a_known_example():
    # mean 3, sd sqrt(2.5), n 5, t(0.975, 4) = 2.7764
    assert interval([1, 2, 3, 4, 5]) == pytest.approx((3, 1.0368, 4.9632), abs=1e-3)
    assert np.isnan(interval([1.0])[1])


def test_difference_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        _, lo, hi = difference(rng.normal(0, 1, 5), rng.normal(1, 3, 5))
        hits += lo <= 1 <= hi
    assert 0.93 < hits / 2000 < 0.98


def write_run(path, seed, values, first=0):
    path.mkdir()
    episodes = [{"seed": first + i, "emissions": v} for i, v in enumerate(values)]
    (path / "evaluation.json").write_text(json.dumps(
        {"training_seed": seed, "sampled_actions": False, "episodes": episodes}))
    return str(path)


def test_episodes_are_averaged_per_training_seed(tmp_path):
    dirs = [write_run(tmp_path / "a", 1, [0, 10]), write_run(tmp_path / "b", 2, [6, 8])]
    assert load_group(dirs)[0] == {"emissions": [5, 7]}
    assert "| emissions | 6.00 [" in table({"base": dirs, "same": dirs})


def test_unfair_comparisons_are_rejected(tmp_path):
    a, twin = write_run(tmp_path / "a", 1, [1]), write_run(tmp_path / "b", 1, [1])
    other = write_run(tmp_path / "c", 2, [1], first=50)
    with pytest.raises(ValueError, match="twice"):
        load_group([a, twin])
    with pytest.raises(ValueError, match="different episodes"):
        load_group([a, other])
    with pytest.raises(ValueError, match="different episodes"):
        table({"x": [a], "y": [other]})
