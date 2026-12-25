from copy import deepcopy

import numpy as np
import math
from typing import Dict, Any
from pathlib import Path
import mdptoolbox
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
        self.statespace = []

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

    from copy import deepcopy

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
        new_state = deepcopy(state)
        new_action = deepcopy(action)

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

    def discretize_state_space1(self):
        """Create discrete bins for each state variable"""
        # Reduce granularity to make problem tractable
        self.coin_bins = np.linspace(
            -self.payment / (2 * self.research_ability) * self.max_timesteps,
            self.payment * self.manufacture_volume * self.total_idx,
            3
        )
        self.carbon_bins = np.linspace(
            -self.require_carbon_idx * self.max_timesteps,
            self.total_idx,
            3
        )
        self.research_yearly_bins = np.linspace(0, self.yearsteps, 3)
        self.labor_bins = np.linspace(
            0,
            self.l_build * self.max_timesteps + self.l_research * self.max_timesteps,
            3
        )
        self.total_green_bins = np.linspace(0, self.total_idx, 3)
        self.on_certificate_bins = [0, 1]
        # Research history as bit patterns (0-2 states per position)
        max_history_len = self.hist_len
        self.history_states = 2 ** max_history_len
        self.timestep = range(0, self.max_timesteps)

        # Calculate total number of states
        self.n_states = (
                len(self.coin_bins) *
                len(self.carbon_bins) *
                len(self.research_yearly_bins) *
                len(self.labor_bins) *
                self.history_states *
                len(self.total_green_bins) *
                len(self.on_certificate_bins) *
                len(self.timestep)

        )

        print(f"Total discrete states: {self.n_states}")

    def discretize_state_space(self):
        # discretize the statespace with more intuitive bins based on the problem structure

        self.coin_bins = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        self.carbon_bins = np.array([0, 1.0, 2.0])
        self.research_yearly_bins = np.array([0])  # or np.array([0, 1]) if you want to allow growth
        self.labor_bins = np.array([0, 1, 2, 3, 4, 5, 6, 7])
        self.total_green_bins = np.array([0, 1])
        self.on_certificate_bins = np.array([0, 1])
        self.timestep = ([0, 1, 2])  # your printed next-states always have t=2
        self.research_count_bins = np.array([0])
        max_history_len = max(self.delay, self.forget)  # used for history bit-encoding
        self.history_states = 2 ** max_history_len

        self.n_states = (
                len(self.coin_bins) *
                len(self.carbon_bins) *
                len(self.research_yearly_bins) *
                len(self.labor_bins) *
                self.history_states *
                len(self.total_green_bins) *
                len(self.on_certificate_bins) *
                len(self.timestep) *
                len(self.research_count_bins)
        )
        print(f"Total discrete states: {self.n_states}")

    def state_to_index(self, s: State) -> int:
        """Convert a State object into a discrete index."""

        # Digitize each scalar field
        coin_idx = np.clip(np.digitize(s.coin, self.coin_bins) - 1, 0, len(self.coin_bins) - 1)
        carbon_idx = np.clip(np.digitize(s.carbon, self.carbon_bins) - 1, 0, len(self.carbon_bins) - 1)
        ryearly_idx = np.clip(np.digitize(s.research_yearly, self.research_yearly_bins) - 1,
                              0, len(self.research_yearly_bins) - 1)
        rcount_idx = np.clip(np.digitize(s.research_count, self.research_count_bins) - 1,
                             0, len(self.research_count_bins) - 1)
        labor_idx = np.clip(np.digitize(s.labor, self.labor_bins) - 1, 0, len(self.labor_bins) - 1)
        total_green_idx = np.clip(np.digitize(s.total_green, self.total_green_bins) - 1,
                                  0, len(self.total_green_bins) - 1)
        on_cert_idx = np.clip(np.digitize(s.on_certificate, self.on_certificate_bins) - 1,
                              0, len(self.on_certificate_bins) - 1)
        timestep_idx = np.clip(np.digitize(s.timestep, self.timestep) - 1,
                               0, len(self.timestep) - 1)

        # Research history → integer
        max_hist_len = self.hist_len
        hist_idx = sum(v * (2 ** i) for i, v in enumerate(s.research_history[:max_hist_len]))
        hist_idx = min(hist_idx, self.history_states - 1)

        # Lexicographic product:
        # coin → carbon → r_yearly → r_count → labor → history → total_green → on_cert → timestep
        index = coin_idx
        index = index * len(self.carbon_bins) + carbon_idx
        index = index * len(self.research_yearly_bins) + ryearly_idx
        index = index * len(self.research_count_bins) + rcount_idx
        index = index * len(self.labor_bins) + labor_idx
        index = index * self.history_states + hist_idx
        index = index * len(self.total_green_bins) + total_green_idx
        index = index * len(self.on_certificate_bins) + on_cert_idx
        index = index * len(self.timestep) + timestep_idx

        return int(index)

    def index_to_state(self, index: int) -> State:
        """Convert a discrete index back to a State object."""

        # Reverse the lexicographic product in reverse order
        timestep_idx = index % len(self.timestep)
        index //= len(self.timestep)

        on_cert_idx = index % len(self.on_certificate_bins)
        index //= len(self.on_certificate_bins)

        total_green_idx = index % len(self.total_green_bins)
        index //= len(self.total_green_bins)

        hist_idx = index % self.history_states
        index //= self.history_states

        labor_idx = index % len(self.labor_bins)
        index //= len(self.labor_bins)

        rcount_idx = index % len(self.research_count_bins)
        index //= len(self.research_count_bins)

        ryearly_idx = index % len(self.research_yearly_bins)
        index //= len(self.research_yearly_bins)

        carbon_idx = index % len(self.carbon_bins)
        index //= len(self.carbon_bins)

        coin_idx = index  # Remaining value

        # Decode research history from bits
        max_hist_len = self.hist_len
        research_history = tuple(
            (hist_idx // (2 ** i)) % 2
            for i in range(max_hist_len)
        )

        # Construct State from bin values
        return State(
            coin=self.coin_bins[coin_idx],
            carbon=self.carbon_bins[carbon_idx],
            research_yearly=int(self.research_yearly_bins[ryearly_idx]),
            research_count=int(self.research_count_bins[rcount_idx]),
            labor=self.labor_bins[labor_idx],
            research_history=research_history,
            total_green=self.total_green_bins[total_green_idx],
            on_certificate=int(self.on_certificate_bins[on_cert_idx]),
            timestep=int(self.timestep[timestep_idx])
        )


    def build_transition_and_reward_matrices(self):
        """Build P[a][s][s'] and R[a][s] using dataclasses and research_count"""

        # self.actions / self.n_actions are built in __init__.
        P = np.zeros((self.n_actions, self.n_states, self.n_states))
        R = np.zeros((self.n_actions, self.n_states))

        print("Building transition matrices with full enumeration...")
        print(f"State space: {self.n_states} states, {self.n_actions} actions")

        states_visited = set()
        transitions_recorded = 0
        sample_transitions = []

        max_hist_len = self.hist_len
        total_combinations = 0

        # === Enumerate State Space ===
        for coin in self.coin_bins:
            for carbon in self.carbon_bins:
                for r_yearly in self.research_yearly_bins:
                    for r_count in self.research_count_bins:
                        for labor in self.labor_bins:
                            for total_green in self.total_green_bins:
                                for on_certificate in self.on_certificate_bins:
                                    for timestep in self.timestep:
                                        for hist_idx in range(self.history_states):

                                            # Decode history bits
                                            r_hist = tuple(
                                                (hist_idx // (2 ** i)) % 2
                                                for i in range(max_hist_len)
                                            )

                                            # Build State dataclass
                                            state = State(
                                                coin=coin,
                                                carbon=carbon,
                                                research_yearly=int(r_yearly),
                                                research_count=int(r_count),
                                                labor=labor,
                                                research_history=r_hist,
                                                total_green=total_green,
                                                on_certificate=on_certificate,
                                                timestep=timestep
                                            )
                                            self.statespace.append(state)
                                            state_idx = self.state_to_index(state)
                                            states_visited.add(state_idx)

                                            # === For each action ===
                                            for a_idx, act in enumerate(self.actions):

                                                # If research fails
                                                if act.research == 1:
                                                    # Success branch
                                                    next_succ = self.state_transition(
                                                        act, state, research_success=1, permit_granted=0)
                                                    next_succ_idx = self.state_to_index(next_succ)
                                                    P[a_idx, state_idx, next_succ_idx] = 1.0 - self.failrate

                                                    # Failure branch: the attempt still costs labor and
                                                    # coin (it is the same action), only the pipeline bit
                                                    # is not set. Zeroing the action here would refund
                                                    # both costs and overvalue research.
                                                    next_fail = self.state_transition(
                                                        act, state, research_success=0, permit_granted=0)
                                                    next_fail_idx = self.state_to_index(next_fail)
                                                    P[a_idx, state_idx, next_fail_idx] = self.failrate

                                                    rew_succ = self.reward(next_succ, state)
                                                    rew_fail = self.reward(next_fail, state)
                                                    R[a_idx, state_idx] = (
                                                            (1 - self.failrate) * rew_succ +
                                                            self.failrate * rew_fail
                                                    )

                                                    # Logging
                                                    if len(sample_transitions) < 5:
                                                        sample_transitions.append({
                                                            "state": state,
                                                            "action": act,
                                                            "next_success": next_succ,
                                                            "next_failure": next_fail,
                                                            "reward_success": rew_succ,
                                                            "reward_failure": rew_fail,
                                                            "expected_reward": R[a_idx, state_idx],
                                                        })

                                                else:
                                                    # Deterministic transition
                                                    next_state = self.state_transition(
                                                        act, state, research_success=1, permit_granted=0)
                                                    next_idx = self.state_to_index(next_state)
                                                    P[a_idx, state_idx, next_idx] = 1.0
                                                    R[a_idx, state_idx] = self.reward(next_state, state)

                                                    if len(sample_transitions) < 5:
                                                        sample_transitions.append({
                                                            "state": state,
                                                            "action": act,
                                                            "next_state": next_state,
                                                            "reward": R[a_idx, state_idx]
                                                        })

                                                transitions_recorded += 1

                                            total_combinations += 1
                                            if total_combinations % 1000 == 0:
                                                print(f"Processed {total_combinations}/{self.n_states} states...")

        print(f"Completed: {total_combinations} states enumerated")

        print("\n=== DIAGNOSTIC INFO ===")
        print(f"Unique state indices visited: {len(states_visited)}")
        print(f"Expected states: {self.n_states}")
        print(f"Transitions recorded: {transitions_recorded}")

        print("\n=== SAMPLE TRANSITIONS ===")
        for i, sample in enumerate(sample_transitions[:3]):
            print(f"\nSample {i + 1}:")
            print(f"  State: {sample['state']}")
            print(f"  Action: {sample['action']}")
            if "next_state" in sample:
                print(f"  Next: {sample['next_state']}")
                print(f"  Reward: {sample['reward']:.2f}")
            else:
                print(f"  Next (success): {sample['next_success']}")
                print(f"  Next (failure): {sample['next_failure']}")
                print(f"  Expected reward: {sample['expected_reward']:.2f}")

        print("\n=== REWARD STATISTICS ===")
        print(f"Reward range: [{R.min():.2f}, {R.max():.2f}]")
        print(f"Non-zero rewards: {(R != 0).sum()} / {R.size}")
        print(f"Positive rewards: {(R > 0).sum()}")
        print(f"Negative rewards: {(R < 0).sum()}")

        return P, R.T

    def verify_state_indexing(self):
        print("\n=== VERIFYING STATE INDEXING ===")

        # Two simple test states
        test_states = [
            State(
                coin=0.0,
                carbon=0.0,
                research_yearly=0,
                research_count=0,
                labor=1,
                research_history=(0, 0),
                total_green=0,
                on_certificate=0,
                timestep=0
            ),
            State(
                coin=2.0,
                carbon=1.0,
                research_yearly=0,
                research_count=0,
                labor=2,
                research_history=(1, 0),
                total_green=0,
                on_certificate=1,
                timestep=1
            ),
        ]

        for s in test_states:
            idx = self.state_to_index(s)
            print(f"State {s} -> index {idx}")

        # Check if distinct states map to distinct indices
        unique_indices = set()
        print("\nChecking first 4 combinations:")
        for coin in self.coin_bins[:2]:
            for carbon in self.carbon_bins[:2]:
                s = State(
                    coin=coin,
                    carbon=carbon,
                    research_yearly=0,
                    research_count=0,
                    labor=1,
                    research_history=(0, 0),
                    total_green=0,
                    on_certificate=0,
                    timestep=0
                )
                idx = self.state_to_index(s)
                unique_indices.add(idx)
                print(f"  (coin={coin}, carbon={carbon}) -> index {idx}")

        print(f"Unique indices from 4 states: {len(unique_indices)} (expected: 4)")

    def solve_mdp(self):
        """Solve the MDP after discretising and validating indexing."""
        self.discretize_state_space()
        self.verify_state_indexing()

        P, R = self.build_transition_and_reward_matrices()

        mdp = mdptoolbox.mdp.PolicyIteration(P, R, discount=self.gamma)
        mdp.run()

        # PolicyIteration is the infinite-horizon solver: mdp.policy is a
        # 1-D sequence of length n_states, NOT (horizon, n_states) as the
        # previous comment claimed. That is sound here only because
        # `timestep` is part of the discretised state, so a stationary
        # policy over the augmented state already encodes time dependence.
        # Callers must index it as policy[state_index].
        self.optimal_policy = np.asarray(mdp.policy)
        assert self.optimal_policy.ndim == 1, self.optimal_policy.shape
        return self.optimal_policy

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
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)


def flatten_components(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten nested component structure from config"""
    env_cfg = cfg.get("env", {})
    components = env_cfg.get("components", [])

    # Convert list of component dicts to single dict
    flattened = {}
    for component in components:
        flattened.update(component)

    return flattened


def main():
    """Main function using YAML config"""
    CONFIG_PATH = Path("/Users/work/PycharmProjects/Carbon-Simulator/rllib/DP/config.yaml")
    cfg = load_config(CONFIG_PATH)

    try:
        dp = DPImpl(cfg)
        print("✓ DP instance created")
        print(f"  - Max timesteps: {dp.max_timesteps}")
        print(f"  - Period length: {dp.yearsteps}")
        print(f"  - Delay: {dp.delay}, Forget: {dp.forget}")
        print(f"  - Failure rate: {dp.failrate}")
    except Exception as e:
        print(f"Failed to initialize DP: {e}")
        import traceback
        traceback.print_exc()
        return None, None

    print("\n" + "=" * 60)
    print("Building and Solving MDP")
    print("=" * 60)

    try:
        policy = dp.solve_mdp()

        if policy is None:
            print("No policy returned (MDP solution failed).")
            return dp, policy

        print("\n" + "=" * 60)
        print("Solution Complete!")
        print("=" * 60)

        # mdptoolbox PolicyIteration returns a vector of size n_states
        print("\nOptimal policy (first 10 states):")
        print(policy[:10])
        print(f"Number of states: {len(policy)}")

        print("\n" + "=" * 60)
        print("Example Decoded Actions:")
        print("=" * 60)

        for s in range(10):
            action_idx = policy[s]
            action = dp.actions[action_idx]
            print(
                f"state={s}: action_idx={action_idx} "
                f"-> (build={action.build}, green={action.green}, "
                f"research={action.research}, move={action.move})"
            )

        print_state_matrix(dp)
        print_optimal_trajectory(dp)
        return dp, policy

    except Exception as e:
        print(f"\nError during MDP solution: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def print_state_matrix(dp, num=10):
    """Print the first `num` states in exact index order (0,1,2,...)."""

    print("\n=== State Matrix Sample ===")

    max_hist_len = max(dp.delay, dp.forget)
    printed = 0

    for state in dp.statespace:

        idx = dp.state_to_index(state)

        # Now states will appear in correct order
        print(f"Index {idx}: {state}")
        printed += 1
        if printed >= num:
            return


def print_optimal_trajectory(dp):
    """Print the optimal action trajectory starting from zero state."""
    print("\n=== Optimal Policy Trajectory from Zero State ===")

    # Initial state (adapt to your model's start state)
    state = State(
        coin=0.0,
        carbon=0.0,
        research_yearly=0,
        research_count=0,
        labor=0,
        research_history=(0, 0),
        total_green=0,
        on_certificate=0,
        timestep=0
    )

    for t in range(dp.max_timesteps):
        idx = dp.state_to_index(state)

        # The previous guard was `if hasattr(dp, "optimal_policy")` with the
        # else branch reading dp.optimal_policy[t, idx] -- i.e. it reached for
        # the attribute that hasattr had just proved absent, so the fallback
        # could only ever raise AttributeError. Branch on the policy's shape,
        # which is what actually varies.
        policy = np.asarray(dp.optimal_policy)
        action_idx = policy[idx] if policy.ndim == 1 else policy[t, idx]

        action = dp.actions[action_idx]

        print(f"Timestep {t}:")
        print(f"  State = {state}")
        print(f"  Action idx = {action_idx},  Action = {action}")

        # Transition
        next_state = dp.state_transition(action, state)

        print(f"  → Next State = {next_state}")
        print(f"Reward = {dp.reward(next_state, state):.2f}")
        state = next_state


if __name__ == "__main__":
    dp_instance, optimal_policy = main()

    if optimal_policy is not None:
        print("\n" + "=" * 60)
        print("✓ Successfully solved MDP!")
        print("=" * 60)
        print("\nYou can now:")
        print("1. Inspect 'optimal_policy' array")
        print("2. Use dp_instance.actions to decode action indices")
        print("3. Increase bin resolution in discretize_state_space()")
        print("4. Adjust horizon in solve_finite_horizon_mdp()")
