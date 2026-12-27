"""Evaluate the trained policies of one run on held-out episodes.

    PYTHONPATH=. python rllib/evaluate.py --run_dir rllib/exp/verify_multi_s1

Writes <run_dir>/evaluation.json. Compare runs with rllib/compare.py.

Actions are sampled, as in training: PPO optimises the random policy, and its
most likely actions alone can behave very differently (for example build once,
then idle). `--greedy` looks at those; it writes evaluation_greedy.json.
"""
import argparse
import json
import re
import time
from pathlib import Path

from Carbon_simulator import foundation
from rllib.config import load_run_config
from rllib.DP.verify import git_sha
from rllib.progress import read_json
from rllib.evaluation import eval_seeds, evaluation_env_config, play_episode


def latest_weights(run_dir):
    """Agent and planner weights of the last checkpoint of the last launch."""
    folders = [p for p in Path(run_dir).glob("ckpts*") if any(p.glob("agent.weights.*"))]
    if not folders:
        raise FileNotFoundError(f"no checkpoints in {run_dir}")
    number = lambda p: int(re.search(r"(\d*)$", p.name).group(1) or 0)
    agent = max(max(folders, key=number).glob("agent.weights.*"), key=number)
    planner = agent.with_name(agent.name.replace("agent.", "planner.", 1))
    return agent, planner


def rllib_policy(trainer, sample=True):
    """Wrap the trained networks as the `act` function play_episode expects."""
    from rllib.env_wrapper import recursive_list_to_np_array
    memory = {}

    def act(obs, first):
        if first:
            memory.clear()
        actions = {}
        for name, o in recursive_list_to_np_array(obs).items():
            policy = "a" if name.isdigit() else "p"
            state = memory.get(name) or trainer.get_policy(policy).get_initial_state()
            actions[name], memory[name], _ = trainer.compute_single_action(
                o, state, policy_id=policy, explore=sample)
        return actions

    return act


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--greedy", action="store_true",
                    help="always take the most likely action instead of sampling")
    ap.add_argument("--split", choices=("test", "tune"), default="test")
    args = ap.parse_args()

    import ray
    import torch
    from rllib.training_script import build_trainer
    from rllib.utils.saving import load_model_weights

    config = load_run_config(args.run_dir / "config.yaml")
    ray.init(num_cpus=1, include_dashboard=False, object_store_memory=10 ** 9)
    trainer = build_trainer(config, evaluation_only=True)
    agent, planner = latest_weights(args.run_dir)
    load_model_weights(trainer, str(agent))
    load_model_weights(trainer, str(planner))

    env_config = evaluation_env_config({"env_config_dict": config["env"]})["env_config_dict"]
    env_config["dense_log_frequency"] = None
    env = foundation.make_env_instance(**env_config)
    act = rllib_policy(trainer, sample=not args.greedy)
    episodes, began = [], time.time()
    for seed in eval_seeds(args.episodes, args.split):
        torch.manual_seed(seed)
        episodes.append(play_episode(env, act, seed))
        if len(episodes) in (1, 2) or len(episodes) % 10 == 0:
            print(f"evaluated {len(episodes)}/{args.episodes} episodes, "
                  f"{(time.time() - began) / len(episodes):.1f} s each", flush=True)

    result = {
        "commit": git_sha(), "checkpoint": str(agent), "training_seed": config["trainer"]["seed"],
        "labour_weight": read_json(args.run_dir / "progress.json").get("labour_weight"),
        "sampled_actions": not args.greedy, "config": config, "episodes": episodes,
    }
    out = args.run_dir / ("evaluation_greedy.json" if args.greedy else "evaluation.json")
    out.write_text(json.dumps(result, indent=1, default=str))
    print(f"{len(episodes)} episodes -> {out}")
    trainer.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
