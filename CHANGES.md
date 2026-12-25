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
- The planner's choices were shifted by one: it could release 26% with a limit
  of 25%, and could never choose 1%.
- The planner was offered a penalty choice that had no effect.
- A learned penalty was multiplied by 10; the thesis defines it as 0 to 100.
- Evaluation restarted the labour cost warm-up, making labour almost free.
- The warm-up ran faster with absolute than with relative rewards.
- The planner log overwrote earlier years with the latest allocation.
- The `defuat`, `eval` and `test` experiments crashed.

Results produced before these fixes need to be re-run.

## Tests

    python -m pytest                                             # simulator, seconds
    PYTHONPATH=. python -m unittest rllib.DP.Unittests rllib.DP.test_parity   # DP, about 5 minutes
