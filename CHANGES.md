# What changed

The simulator is based on [xwanghan/Carbon-Simulator](https://github.com/xwanghan/Carbon-Simulator)
(Wang et al. 2024, arXiv:2406.07875), which builds on the AI Economist.

## One codebase instead of branches

The thesis used separate branches for the many-agent version, the single-agent
version and the validation. They are now settings of the same simulator.

| Version | Where it was | Now |
|---|---|---|
| Many agents | `multiagent` (`a4ccee8`) | `rllib/configs/multi_agent.yaml` |
| Single agent, no auction | `single_agent` (tag `thesis-2025-12-04`) | `rllib/configs/single_agent.yaml` |
| Validation against the DP | `verification-rebuild` | `rllib/DP/`, `rllib/RL/train_v2.py` |

A config can `extends:` another one and list only the differences. Setting a
component to `null` removes it.

| Choice | Setting | Values |
|---|---|---|
| Certificate banking | `CarbonRedistribution.banking` | `false` (expire), `true` (carry over) |
| Reward | `env.reward_type` | `relative`, `absolute` |
| Government | `CarbonRedistribution.planner_mode` | `active` (learned), `inactive` (fixed) |
| Fixed schedule | `years_predefined` | `flat`, `decreasing`, `convex`, `table` |
| Split between firms | `agents_predefined` | `None` (equal), `grandfathering_e`, `grandfathering_ml` |
| Penalty | `fixed_punishment` | a number, or `null` for the planner's choice (0 to 100) |
| Firms | `Carbon_component.firm_profiles` | rows of (research ability, volume) |

The DP uses the relative reward and expiring certificates, so only that
combination can be validated against it.

## Bugs fixed after the thesis

Fixed on `verification-rebuild`: see its commit messages. Fixed here:

- A fixed government supplied only firm 0 and crashed when its schedule was
  shorter than the episode. Shortfalls were counted twice.
- The network's memory (LSTM) mixed up steps of different episodes during
  training, but not while playing. PPO therefore updated a policy that was not
  the one that had acted. This affects every earlier many-agent and single-agent
  training run, not the validation, which uses another network.
- The planner's choices were shifted by one: it could release 26% with a limit
  of 25%, and could never choose 1%.
- The planner was offered a penalty choice that had no effect.
- A learned penalty was multiplied by 10; the thesis defines it as 0 to 100.
- Evaluation restarted the labour cost warm-up, making labour almost free.
- Evaluation always took the most likely action, but PPO trains the random policy.
  A firm could then look idle although the trained policy produces. It now samples.
- The warm-up ran faster with absolute than with relative rewards.
- The planner log overwrote earlier years with the latest allocation.
- Penalties were charged before the last production step of each year, so every
  firm had one unpunished step a year. The DP charged after it.
- When firms were in debt on average, the learned government was rewarded for
  uncovered emissions and inequality. Its objective is unchanged as long as no
  firm is in debt.
- Fixed schedules lost certificates to rounding, so their caps differed. The
  fractions now carry over to the next year.
- The `defuat`, `eval` and `test` experiments crashed.

Results produced before these fixes need to be re-run.

## Validation without buckets

The old DP sorted states into 4032 buckets. That pinned research to a single
value, and after later fixes the solver no longer ran at all, because research
success and failure could fall into the same bucket. The buckets are gone.
`rllib/DP/reduced_dp.py` merges states only if their futures are identical,
which gives the same values as the full DP `rllib/DP/exact_dp.py`.

With the original settings, building in every step is optimal, so agreement
with the DP showed little. `rllib/DP/scarce.yaml` is a harder problem whose
optimum uses all four actions.

    PYTHONPATH=. python rllib/RL/train_v2.py --run_dir rllib/exp/verify_v2_s1 --seed 1

## Evaluation

W&B only monitors training. Results come from frozen policies, played on
held-out episodes with the full labour cost. Intervals are computed across
training seeds, not episodes.

    PYTHONPATH=. python rllib/evaluate.py --run_dir <run>      # writes evaluation.json
    PYTHONPATH=. python rllib/compare.py a=<run>,<run> b=<run>,<run>

## Running experiments

`rllib/experiments.py` replaces `run_all.sh` and `train.sh`. See `EXPERIMENTS.md`.

## Tests

    python -m pytest                                             # about 2 minutes
    PYTHONPATH=. python -m unittest rllib.DP.Unittests rllib.DP.test_parity   # DP, about 5 minutes
