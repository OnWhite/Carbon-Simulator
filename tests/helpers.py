"""Shared helpers: build environments from the shipped configs, play random episodes."""
import copy
from pathlib import Path

import numpy as np


from Carbon_simulator import foundation
from rllib.config import load_run_config

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = sorted(p.parent.name for p in (REPO / "rllib" / "exp").glob("*/config.yaml"))


def env_config(name="verify_multi_s1", **redistribution):
    """The `env` block of an experiment, with CarbonRedistribution overrides."""
    cfg = load_run_config(REPO / "rllib" / "exp" / name / "config.yaml")["env"]
    cfg = copy.deepcopy(cfg)
    cfg["dense_log_frequency"] = None
    for component in cfg["components"]:
        if "CarbonRedistribution" in component:
            component["CarbonRedistribution"].update(redistribution)
    return cfg


def make_env(cfg, seed=1):
    env = foundation.make_env_instance(**copy.deepcopy(cfg))
    env.seed(seed)
    return env


def _pick(sizes, mask, rng):
    """One allowed action per head."""
    out, i = [], 0
    for n in np.atleast_1d(sizes):
        out.append(int(rng.choice(np.flatnonzero(mask[i:i + n]))))
        i += n
    return out


def random_actions(env, obs, rng):
    actions = {}
    for agent in env.all_agents:
        mask = np.asarray(obs[str(agent.idx)]["action_mask"])
        if agent.multi_action_mode:
            actions[str(agent.idx)] = _pick(agent.action_spaces, mask, rng)
        else:
            actions[str(agent.idx)] = int(rng.choice(np.flatnonzero(mask)))
    return actions


def idle_actions(env):
    return {
        str(a.idx): [0] * len(np.atleast_1d(a.action_spaces)) if a.multi_action_mode else 0
        for a in env.all_agents
    }


def run_episode(env, seed=0):
    """Play one random episode; returns the number of steps taken."""
    rng, obs, done, steps = np.random.default_rng(seed), env.reset(), False, 0
    while not done:
        obs, _, d, _ = env.step(random_actions(env, obs, rng))
        done, steps = d["__all__"], steps + 1
    return steps


def yearly_certificates(env):
    """Certificates handed to each firm in every year, with all agents idle."""
    env.reset()
    years = []
    for t in range(env.episode_length):
        env.step(idle_actions(env))
        if t % env.period == 0:
            years.append([a.state["Startidx"] for a in env.world.agents])
    return years
