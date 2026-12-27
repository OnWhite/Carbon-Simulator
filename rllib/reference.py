"""Scores of two simple hand-written rules, for judging the trained firms.

    PYTHONPATH=. python rllib/reference.py tune2

    stay_in_cap      produce until the certificates run out, never research
    research_first   research early, refresh it now and then, produce within the cap

They play the same episodes as the plan's evaluation, under its fixed government.
The rules read the simulator directly and are not optimal: they are a bar that
well-trained firms should pass, not an upper limit. With several firms all of
them follow the same rule, which need not be an equilibrium.
"""
import argparse

import numpy as np

from Carbon_simulator import foundation
from rllib.evaluation import eval_seeds, evaluation_env_config, play_episode

# (research attempts at the start, steps between later attempts or None)
RULES = {"stay_in_cap": (0, None), "research_first": (28, 25)}
BUILD, RESEARCH = 1, 2
MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0))  # the last four actions, in order


def openness(world, loc, depth=2):
    """0 if a tile is taken, otherwise higher the more free tiles surround it."""
    r, c = loc
    rows, cols = world.world_size
    if not (0 <= r < rows and 0 <= c < cols) or world.location_landmarks(r, c) or world.location_resources(r, c):
        return 0.0
    if not depth:
        return 1.0
    return 1 + 0.25 * sum(openness(world, (r + dr, c + dc), depth - 1) for dr, dc in MOVES)


def rule(env, first_attempts, every):
    """The `act` function play_episode expects."""
    production, movement = env.get_component("Carbon_component"), env.get_component("Gather")
    cost = production.payment / 2
    attempts, last = {}, {}
    # Its own generator, so that the rule does not change the episode's randomness.
    # Without random ties, a firm on used-up land can walk back and forth forever.
    ties = np.random.default_rng(0)

    def choose(agent, now, can_move):
        if production.agent_can_build(agent):
            due = attempts[agent.idx] < first_attempts or (every and now - last[agent.idx] >= every)
            if due and agent.state["inventory"]["Coin"] > cost:
                attempts[agent.idx] += 1
                last[agent.idx] = now
                return RESEARCH
            needed = (production.require_Carbon_idx * agent.state["Manufacture_volume"]
                      * agent.state["Carbon_emission_rate"])
            return BUILD if agent.state["inventory"]["Carbon_idx"] >= needed else 0
        options = np.flatnonzero(can_move > 0)
        if not len(options):
            return 0
        r, c = agent.loc
        best = max(options, key=lambda i: (openness(env.world, (r + MOVES[i][0], c + MOVES[i][1])), ties.random()))
        return int(np.ravel(agent.action_spaces)[0]) - 4 + int(best)

    def act(obs, first):
        if first:
            attempts.update({a.idx: 0 for a in env.world.agents})
            last.update({a.idx: 0 for a in env.world.agents})
        now, can_move = env.world.timestep + 1, movement.generate_masks()
        actions = {str(a.idx): choose(a, now, can_move[a.idx]) if now % env.period != 1 else 0
                   for a in env.world.agents}
        actions["p"] = [0] * len(np.ravel(env.world.planner.action_spaces))
        return actions

    return act


def score(env_config, name, seeds):
    config = evaluation_env_config({"env_config_dict": env_config})["env_config_dict"]
    config["dense_log_frequency"] = None
    env = foundation.make_env_instance(**config)
    act = rule(env, *RULES[name])
    episodes = [play_episode(env, act, seed) for seed in seeds]
    return {k: float(np.mean([e[k] for e in episodes])) for k in episodes[0] if k != "seed"}


def main():
    from rllib.experiments import load_plan, plan_runs
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()
    plan, config = load_plan(args.plan), plan_runs(args.plan)[0][1]
    government = next(c["CarbonRedistribution"] for c in config["env"]["components"] if "CarbonRedistribution" in c)
    if government["planner_mode"] != "inactive":
        raise SystemExit("the rules need a fixed government; the plan's first variant has a learned one")
    columns = ("utility_per_firm", "output", "emissions", "uncovered_emissions", "research_level", "coin_per_firm")
    print("| rule | " + " | ".join(columns) + " |\n" + "|---" * (len(columns) + 1) + "|")
    for name in RULES:
        result = score(config["env"], name, eval_seeds(args.episodes, plan["eval_split"]))
        print(f"| {name} | " + " | ".join(f"{result[c]:.2f}" for c in columns) + " |", flush=True)


if __name__ == "__main__":
    main()
