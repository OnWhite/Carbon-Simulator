from copy import copy

import numpy as np
import math
from typing import Dict, Any
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Action:
    build: int
    green: int
    research: int
    move: int


@dataclass
class State:
    coin: float
    carbon: float
    research_yearly: int
    research_count: int
    labor: float
    research_history: Tuple[int, ...]
    total_green: float
    on_certificate: int
    timestep: int


class DPImpl:
    """
    State: [
        state.coin_total, state.carbon_idx_total, action.research_total, state.research_yearly,
        state.labor_total, state.research_history_arr, state.total_action.green, pos_xy
    ]
    Action: [action.build, action.green, action.research, action.move]
    Planner: list of (year_percent, punishment)
    """

    def __init__(self, cfg: Dict[str, Any]):
        env = cfg["env"]
        comps = flatten_components(cfg)

        # Direct from config
        self.payment: float = comps["Carbon_component"].get("payment", 10)
        self.require_carbon_idx: float = comps["Carbon_component"].get("require_Carbon_idx", 1.0)
        self.lowest_rate: float = comps["Carbon_component"].get("lowest_rate", 0.1)
        self.a: float = comps["Carbon_component"].get("research_setting", {})[1]
        self.failrate: float = comps["Carbon_component"].get("random_fails")
        self.delay: int = comps["Carbon_component"]["delay"]
        self.forget: int = comps["Carbon_component"]["forget"]
        self.yearsteps: int = env.get("period", 50)
        self.total_idx: int = comps["CarbonRedistribution"].get("total_idx", 200)
        self.isoelastic_eta: float = env.get("isoelastic_eta", 0.23)
        self.energy_cost: float = env.get("energy_cost", 0.1)
        self.energy_warmup_constant: float = env.get("energy_warmup_constant", 1)

        # Mapped / renamed
        self.collect_cost: float = comps.get("Gather", {}).get("collect_cost_coin", 10)

        # Required extras (must be provided somewhere in cfg; raise if missing)
        self.research_ability = comps.get("research_ability", 1)
        self.manufacture_volume = comps.get("manufacture_volume", 1)
        self.collectidx = comps.get("Gather", {}).get("collect_idx", 1.0)
        self.l_move = comps.get("Gather", {}).get("move_labor", 1)
        self.l_build = comps["Carbon_component"].get("labor", 1)
        self.l_research = comps["Carbon_component"].get("labor", 1)
        self.l_green = comps.get("Gather", {}).get("collect_labor", 1)
        # Yearly planner schedule as (allocation_percent, punishment) per year.
        #
        # This used to be hard-coded to a single year, [(100, 5)], which meant a
        # multi-year horizon received an allocation in year 0 and nothing after.
        # Set `dp.planner_schedule` in the config to pin it explicitly; the
        # fallback repeats the year-0 entry (a flat schedule) for long enough to
        # cover any horizon we solve, using the configured fixed punishment.
        _explicit = (cfg.get("dp") or {}).get("planner_schedule")
        if _explicit:
            self.planner = [(float(pct), float(pun)) for pct, pun in _explicit]
        else:
            _pun = float(comps["CarbonRedistribution"].get("fixed_punishment", 5))
            self.planner = [(100.0, _pun)] * 64
        self.left_envidx = 0
        self.greenbudget: float = 0.0
        self.max_greenbudget = 0.0
        self.max_timesteps = env.get("episode_length", 2)
        self.max_greenbudget = (1 / 3) * self.total_idx
        ws = env.get("world_size", (100, 100))
        self.worldsize = ws[0] * ws[1]

        # Probabilities of the two exogenous shocks. Kept here so the exact
        # solver and the gym env cannot disagree about them.
        self.p_research_success: float = 1.0 - self.failrate

        # Research history buffer length. Produce_and_Invest allocates
        # [0] * (max(delay, forget) + 1) and indexes [delay] unguarded, so it
        # is always one longer than the largest index it reads. The DP used
        # max(delay, forget) and guarded the read with `len(hist) > delay`,
        # which silently swallowed the out-of-range case: at delay == forget
        # the buffer was length 1, the guard was false, and a successful
        # research attempt could never mature at any horizon.
        self.hist_len: int = max(self.delay, self.forget) + 1
        self.p_permit: float = self.max_greenbudget / self.worldsize

        # The action set is a property of the model, not of the solve.
        # It used to be created inside build_transition_and_reward_matrices,
        # so `dp.actions` raised AttributeError on a freshly built DPImpl --
        # which is exactly how train_file.compare_rl_to_dp and
        # print_optimal_trajectory consume it. CarbonEnv builds the same list
        # independently; this is now the one definition both can share.
        self.actions = [
            Action(b, g, r, m)
            for b in (0, 1)
            for g in (0, 1)
            for r in (0, 1)
            for m in (0, 1)
        ]
        self.n_actions = len(self.actions)

        # Discount lives with the model so the tabular solve and the exact
        # solver cannot disagree about it; solve_mdp used to hardcode 0.998
        # while ExactDP read it from the config.
        self.gamma: float = float(
            (cfg.get("agent_policy") or {}).get("gamma", 0.998)
        )

    def state_transition(
            self,
            action: Action,
            state: State,
            *,
            research_success: int = 1,
            permit_granted: int = 0,
    ) -> State:
        """Deterministic transition.

        The two exogenous shocks are ARGUMENTS, never drawn here, so that the
        same function can be used to build an exact expectation (dynamic
        program) and to step a sampled environment (RL).

            research_success  1 if a research attempt lands in the pipeline.
                              Costs are paid either way, matching
                              Produce_and_Invest.component_step, where the
                              labor/coin lines sit outside the success branch.
            permit_granted    1 if a move yields a green-project certificate.

        Defaults describe the no-shock branch (research lands, no permit) and
        exist only so the legacy unit tests keep their meaning; every caller in
        the exact solver passes both explicitly.
        """
        new_state = copy(state)
        new_action = copy(action)

        # Research history must become a list for mutation
        hist = list(new_state.research_history)
        if len(hist) < self.hist_len:
            hist = hist + [0] * (self.hist_len - len(hist))

        # Year bucket logic
        start_idx = 0
        if new_state.timestep % self.yearsteps == 0:
            new_state.research_yearly = 0
            year = new_state.timestep // self.yearsteps
            if year < len(self.planner):
                year_pct = self.planner[year][0]
                start_idx = (year_pct / 100.0) * 0.5 * self.total_idx

        # Pipeline logic
        if new_state.research_yearly > 0 and sum(hist[: self.forget]) == 0:
            new_state.research_yearly -= 1
            new_state.research_count -= 1
            hist[0] = 2
        assert len(hist) > self.delay, (
            f"research history of length {len(hist)} cannot be indexed at "
            f"delay={self.delay}; expected length {self.hist_len}")
        if hist[self.delay] == 1:
            new_state.research_yearly += 1
            new_state.research_count += 1

        total_power_eff = math.exp(-new_state.research_count * self.a * self.research_ability)
        green_rate = max(1.0 - new_state.total_green / (total_power_eff + new_state.total_green), 0)
        emit_rate = max(total_power_eff * green_rate, self.lowest_rate)

        # Shift history
        hist[1:] = hist[:-1]
        hist[0] = 1 if (new_action.research and research_success) else 0

        # Green budget
        if new_state.total_green >= self.max_greenbudget and new_action.green:
            new_action.green = 0
        elif new_action.green and new_state.on_certificate == 1:
            new_state.total_green += self.collectidx
            new_state.on_certificate = 0
        elif new_action.green:
            new_action.green = 0

        # Move → certificate (exogenous, supplied by the caller)
        if new_action.move == 1 and permit_granted:
            new_state.on_certificate = 1

        # Coin update
        new_state.coin += (
                self.payment * self.manufacture_volume * new_action.build
                - self.collect_cost * new_action.green
                - self.payment / (2 * self.research_ability) * new_action.research
        )

        # Carbon update
        if start_idx != 0:
            new_state.carbon = start_idx
        new_state.carbon += (
                - self.require_carbon_idx * self.manufacture_volume * new_action.build * emit_rate
                + self.collectidx * new_action.green
        )

        # Labor update
        new_state.labor += (
                self.l_build * new_action.build
                + self.l_research * new_action.research * self.research_ability
                + self.l_green * new_action.green
                + self.l_move * new_action.move
        )

        # Yearly punishment
        if (new_state.timestep + 1) % self.yearsteps == 0:
            year = min(new_state.timestep // self.yearsteps, len(self.planner) - 1)
            punish = self.planner[year][1]
            if new_state.carbon < 0:
                new_state.coin -= (-new_state.carbon) * punish
                new_state.carbon = 0

        # Finalise
        new_state.research_history = tuple(hist)
        new_state.timestep += 1
        return new_state

    def utility(self, s: State) -> float:
        """Level utility of a state: isoelastic coin minus labor.

        The labor coefficient anneals with the state's own timestep, so two
        states at different timesteps are scored with their own weights --
        the convention Carbon_env.get_current_optimization_metrics uses.
        """
        weight = 1.0  # a warm-up constant of 0 means no warm-up, as in Carbon_env
        if self.energy_warmup_constant > 0:
            weight -= math.exp(-s.timestep / self.energy_warmup_constant)
        labor_coeff = self.energy_cost * weight

        return isoelastic_coin_minus_labor(
            coin_endowment=s.coin,
            total_labor=s.labor,
            isoelastic_eta=self.isoelastic_eta,
            labor_coefficient=labor_coeff,
        )

    def reward(self, s: State, prev: State) -> float:
        """Marginal utility of the transition prev -> s.

        This returned the level utility of `s` while Carbon_env.compute_reward
        also returned a level. Both now return the delta, so DP, single-agent
        RL and MARL optimise the same objective.

        `prev` is required rather than defaulting, so any call site not updated
        to pass the predecessor fails loudly instead of silently reverting to
        the level.
        """
        return self.utility(s) - self.utility(prev)


def isoelastic_coin_minus_labor(
        coin_endowment, total_labor, isoelastic_eta, labor_coefficient
):
    assert 0 <= isoelastic_eta <= 1.0
    if isoelastic_eta == 1.0:
        util_c = np.log(np.maximum(1, coin_endowment))
    else:
        if np.all(np.asarray(coin_endowment) >= 0):
            util_c = (coin_endowment ** (1 - isoelastic_eta) - 1) / (1 - isoelastic_eta)
        else:
            util_c = coin_endowment - 1
    util_l = total_labor * labor_coefficient
    return float(util_c - util_l)


def load_config(path: Path) -> Dict[str, Any]:
    from rllib.config import load_run_config
    return load_run_config(path)


def flatten_components(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested component structure from config"""
    env_cfg = cfg.get("env", {})
    components = env_cfg.get("components", [])

    # Convert list of component dicts to single dict
    flattened = {}
    for component in components:
        flattened.update(component)

    return flattened
