"""Merging states must not change any value: compare with the unmerged DP."""
import pytest

from rllib.DP.DynamicProgram import DPImpl, load_config
from rllib.DP.exact_dp import ALL_ACTIONS, ExactDP, state_key
from rllib.DP.reduced_dp import ReducedDP, canonical_state
from rllib.DP.verify import optimal_action_of, verify
from rllib.RL.CarbonEnv import CarbonEnv
from tests.helpers import REPO

EASY, SCARCE = REPO / "rllib/DP/config.yaml", REPO / "rllib/DP/scarce.yaml"


def model(path, horizon, period=None, delay=None, forget=None, total_idx=None, warmup=None):
    cfg = load_config(path)
    parts = {k: v for c in cfg["env"]["components"] for k, v in c.items()}
    for block, key, value in (
        (cfg["env"], "period", period), (cfg["env"], "energy_warmup_constant", warmup),
        (parts["Carbon_component"], "delay", delay), (parts["Carbon_component"], "forget", forget),
        (parts["CarbonRedistribution"], "total_idx", total_idx),
    ):
        if value is not None:
            block[key] = value
    return ReducedDP(DPImpl(cfg), horizon)


CASES = [
    (EASY, 4, {}),
    (SCARCE, 5, {}),
    (SCARCE, 5, dict(period=2, delay=0, forget=2)),
    (SCARCE, 5, dict(period=5, delay=2, forget=1)),
    (SCARCE, 5, dict(period=4, delay=1, forget=4, total_idx=6)),
    (SCARCE, 5, dict(period=5, delay=3, forget=2, warmup=0)),
]


@pytest.mark.parametrize("path, horizon, options", CASES)
def test_same_value_in_every_reachable_state(path, horizon, options):
    small = model(path, horizon, **options)
    full = ExactDP(small.dp, horizon=horizon, gamma=small.gamma)
    small.solve()
    full.solve()
    assert small.total_states() < full.total_states()
    for t, layer in enumerate(full.layers):
        for key, s in layer.states.items():
            merged = small.values[t][state_key(canonical_state(small.dp, s))]
            assert full.values[t][key] == pytest.approx(
                merged + small.labor_value[t] * s.labor, abs=1e-9)


@pytest.mark.parametrize("action", [8, 1, 14])
def test_policy_values_match_the_full_dp(action):
    small = model(SCARCE, 5)
    full = ExactDP(small.dp, horizon=5, gamma=small.gamma)
    assert small.regret(lambda s: action)["v_pi"] == pytest.approx(full.regret(lambda s: action)["v_pi"])


def test_optimal_policy_has_no_regret_and_full_agreement():
    dp = model(SCARCE, 6)
    dp.solve()
    report = verify(dp, optimal_action_of(dp), label="self")
    assert report.abs_regret == pytest.approx(0)
    assert report.agree_unweighted == 1 and report.agree_occupancy_weighted == pytest.approx(1)


def test_scarce_problem_is_not_trivial():
    dp = model(SCARCE, 6)
    use = dp.action_use()
    assert min(use.values()) > 0.2  # every action has a role in the optimum
    v_star = dp.regret(lambda s: 0)["v_star"]
    for action in range(len(ALL_ACTIONS)):  # no constant policy comes close
        assert dp.regret(lambda s: action)["v_pi"] < 0.5 * v_star


def test_agent_observes_the_merged_state():
    env = CarbonEnv({"config_path": str(SCARCE)})
    env.reset(seed=0)
    for action in (8, 3, 9):
        env.step(action)
    merged = canonical_state(env.dp, env.state)
    assert (env._state_to_obs(env.state) == env._state_to_obs(merged)).all()
    assert env.observation_space.shape == env._state_to_obs(merged).shape


def test_every_reachable_state_fits_the_observation_space():
    env = CarbonEnv({"config_path": str(SCARCE)})
    dp = ReducedDP(env.dp)
    for layer in dp.enumerate_reachable():
        for s in layer.states.values():
            assert env.observation_space.contains(env._state_to_obs(s)), s
