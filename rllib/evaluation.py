"""Evaluate frozen policies: full labour cost, held-out seeds, outcome metrics."""
import copy

import numpy as np

from Carbon_simulator.foundation.scenarios.utils import rewards


def evaluation_env_config(train_env_config):
    """Copy of the RLlib env config that charges the full labour cost.

    During training the labour cost warms up over many episodes. That counter
    lives in the environment, so a fresh evaluation environment would restart
    it and treat labour as almost free. A warm-up constant of 0 turns it off.
    """
    config = copy.deepcopy(dict(train_env_config))
    config["env_config_dict"]["energy_warmup_constant"] = 0
    return config


# Training seeds are below 66 million, so these episodes are never trained on.
FIRST_EVAL_SEED = 2_000_000_000


def eval_seeds(n, split="test"):
    """`tune` episodes are for choosing settings, `test` episodes for results."""
    first = FIRST_EVAL_SEED + {"test": 0, "tune": 1_000_000}[split]
    return [first + i for i in range(n)]


def play_episode(env, act, seed):
    """Play one episode of a foundation env and return its outcome.

    `act(obs, first)` maps observations to actions; `first` marks a new episode
    so that recurrent policies can reset their memory.
    """
    env.seed(seed)
    obs, done, first = env.reset(), False, True
    penalties = issued = output = 0.0
    while not done:
        obs, _, d, _ = env.step(act(obs, first))
        done, first = d["__all__"], False
        for a in env.world.agents:
            penalties += a.state["Cum_Punishment"]
            issued += a.state["Startidx"]
            output += a.state["Build"]

    firms = env.world.agents
    coin = np.array([a.total_endowment("Coin") for a in firms], dtype=float)
    emissions = sum(a.state["endogenous"]["Carbon_emission"] for a in firms)
    uncovered = float(np.sum(env.world.planner.state["settlement_idx"]))
    auctions = [c for c in env._components if c.name == "Carbon_auction"]
    trades = [t for c in auctions for step in c.executed_trades for t in step]
    n = len(firms)
    return {
        "seed": seed,
        "output": output,
        "emissions": float(emissions),
        "emissions_per_output": float(emissions / output) if output else float("nan"),
        "certificates_issued": issued,
        "uncovered_emissions": uncovered,
        "penalties": penalties,
        "coin_per_firm": float(coin.mean()),
        "firms_in_debt": int((coin < 0).sum()),
        "equality": float(rewards.get_equality(np.maximum(coin, 0))),  # debt counts as 0
        "utility_per_firm": float(np.mean([env.curr_optimization_metric[a.idx] for a in firms])),
        "labour_per_firm": sum(a.state["endogenous"]["Labor"] for a in firms) / n,
        "green_projects": float(np.sum(env.world.maps.get("Green_project"))),
        "research_level": sum(a.state["Research_count"][0] for a in firms) / n,
        "trades": len(trades),
        "trade_price": float(np.mean([t["price"] for t in trades])) if trades else float("nan"),
    }
