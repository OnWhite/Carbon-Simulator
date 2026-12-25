"""Exact dynamic program on merged states. No buckets, no rounding of values.

Two states are merged only if every future reward and transition is the same
from both, so the optimum is identical to ExactDP's. tests/test_reduced_dp.py
checks this on every reachable state.

ExactDP stays as the slow, obviously correct reference.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from rllib.DP.DynamicProgram import DPImpl, State, load_config
from rllib.DP.exact_dp import ALL_ACTIONS, Layer, StateKey, start_state, state_key

ActionOf = Callable[[State], int]
GREEN = 4  # ALL_ACTIONS index = 8*build + 4*green + 2*research + move


def can_build_green(dp: DPImpl, s: State) -> bool:
    return s.on_certificate == 1 and s.total_green < dp.max_greenbudget


def effective_action(dp: DPImpl, s: State, a: int) -> int:
    """Building green without a usable permit does nothing, so drop it."""
    return a - GREEN if ALL_ACTIONS[a].green and not can_build_green(dp, s) else a


def canonical_state(dp: DPImpl, s: State) -> State:
    """Remove everything from a state that cannot affect the future."""
    step = s.timestep % dp.yearsteps
    year = s.timestep // dp.yearsteps
    new_year = step == 0

    carbon = s.carbon
    if new_year and year < len(dp.planner) and dp.planner[year][0] * dp.total_idx > 0:
        carbon = 0.0  # about to be replaced by the new allocation
    elif not new_year:
        # Certificates expire at year end, so more than the firm can still use
        # this year is worth nothing. The emission rate is at most 1.
        usable = (dp.yearsteps - step) * dp.require_carbon_idx * dp.manufacture_volume
        carbon = min(carbon, usable)

    # A success matters until it matures. After that, and for the marker 2 that
    # forgetting leaves behind, only the most recent entry in the forgetting
    # window matters.
    history, seen = [], False
    for i, x in enumerate(s.research_history):
        if x == 1 and i <= dp.delay:
            history.append(1)
            seen = True
        elif x and i < dp.forget and not seen:
            history.append(2)
            seen = True
        else:
            history.append(0)

    return replace(
        s,
        labor=0.0,  # enters utility linearly, so it never changes a decision
        carbon=carbon,
        research_yearly=0 if new_year else s.research_yearly,
        research_history=tuple(history),
        on_certificate=s.on_certificate if s.total_green < dp.max_greenbudget else 0,
    )


class ReducedDP:
    """Drop-in for ExactDP in verify(). Policies are functions of canonical states."""

    def __init__(self, dp: DPImpl, horizon: Optional[int] = None, gamma: Optional[float] = None):
        self.dp = dp
        self.horizon = int(dp.max_timesteps if horizon is None else horizon)
        self.gamma = float(dp.gamma if gamma is None else gamma)
        self.p_research = float(dp.p_research_success)
        self.p_permit = float(dp.p_permit)
        self.layers: List[Layer] = []
        self.values: List[Dict[StateKey, float]] = []
        self.policy: List[Dict[StateKey, int]] = []

        # labor_value[t]: value of carrying one unit of past labour at time t.
        # It only comes from the warm-up raising the price of labour later on.
        self.labor_value = np.zeros(self.horizon + 1)
        for t in range(self.horizon - 1, -1, -1):
            self.labor_value[t] = (
                self._labor_price(t) - self._labor_price(t + 1)
                + self.gamma * self.labor_value[t + 1])

    def _labor_price(self, t: int) -> float:
        def utility(labor):
            return self.dp.utility(State(0.0, 0.0, 0, 0, labor, (), 0.0, 0, t))
        return utility(0.0) - utility(1.0)

    def start_state(self) -> State:
        return canonical_state(self.dp, start_state(self.dp))

    def total_states(self) -> int:
        return sum(len(layer) for layer in self.layers)

    def _shocks(self, action):
        research = ((self.p_research, 1), (1 - self.p_research, 0)) if action.research else ((1.0, 0),)
        permit = ((self.p_permit, 1), (1 - self.p_permit, 0)) if action.move else ((1.0, 0),)
        return [(p * q, r, m) for p, r in research for q, m in permit if p * q > 0]

    def enumerate_reachable(self, cap: Optional[int] = None) -> List[Layer]:
        s0 = self.start_state()
        self.layers = [Layer(0, {state_key(s0): s0})]
        self._moves = []
        for t in range(self.horizon):
            index: Dict[StateKey, int] = {}
            states: Dict[StateKey, State] = {}
            rows, probs, nexts, rewards = [], [], [], []
            effective = np.empty((len(self.layers[t]), 16), dtype=np.int64)
            for i, s in enumerate(self.layers[t].states.values()):
                for a, action in enumerate(ALL_ACTIONS):
                    effective[i, a] = effective_action(self.dp, s, a)
                    if effective[i, a] != a:
                        continue
                    for p, r, m in self._shocks(action):
                        raw = self.dp.state_transition(action, s, research_success=r, permit_granted=m)
                        merged = canonical_state(self.dp, raw)
                        key = state_key(merged)
                        if key not in index:
                            index[key] = len(index)
                            states[key] = merged
                            if cap is not None and len(index) > cap:
                                raise RuntimeError(f"layer t={t + 1} exceeded cap {cap}")
                        rows.append(16 * i + a)
                        probs.append(p)
                        nexts.append(index[key])
                        rewards.append(self.dp.reward(raw, s)
                                       + self.gamma * self.labor_value[t + 1] * raw.labor)
            self._moves.append((np.array(rows), np.array(probs), np.array(nexts),
                                np.array(rewards), effective))
            self.layers.append(Layer(t + 1, states))
        return self.layers

    def _q(self, t: int, next_values: np.ndarray) -> np.ndarray:
        """Q[state, action], with ineffective actions equal to their effective twin."""
        rows, probs, nexts, rewards, effective = self._moves[t]
        q = np.bincount(rows, probs * (rewards + self.gamma * next_values[nexts]),
                        minlength=effective.size).reshape(effective.shape)
        return np.take_along_axis(q, effective, axis=1)

    def solve(self):
        if not self.layers:
            self.enumerate_reachable()
        self._v = [None] * self.horizon + [np.zeros(len(self.layers[-1]))]
        best = [None] * self.horizon
        for t in range(self.horizon - 1, -1, -1):
            q = self._q(t, self._v[t + 1])
            best[t] = q.argmax(axis=1)
            self._v[t] = q.max(axis=1)
        self._best = best
        self.values = [dict(zip(l.states, v.tolist())) for l, v in zip(self.layers, self._v)]
        self.policy = [dict(zip(l.states, b.tolist())) for l, b in zip(self.layers, best)] + [{}]
        return self.values, self.policy

    def _actions(self, action_of: ActionOf) -> List[np.ndarray]:
        return [np.array([action_of(s) for s in layer.states.values()])
                for layer in self.layers[:-1]]

    def regret(self, action_of: ActionOf) -> Dict[str, float]:
        if not self.values:
            self.solve()
        actions = self._actions(action_of)
        v = np.zeros(len(self.layers[-1]))
        for t in range(self.horizon - 1, -1, -1):
            v = self._q(t, v)[np.arange(len(actions[t])), actions[t]]
        v_star, v_pi = float(self._v[0][0]), float(v[0])
        scale = abs(v_star) if abs(v_star) > 1e-12 else 1.0
        return {"v_star": v_star, "v_pi": v_pi, "abs_regret": v_star - v_pi,
                "rel_regret": (v_star - v_pi) / scale}

    def visits(self, actions: List[np.ndarray]) -> List[np.ndarray]:
        """Probability of being in each state when following `actions`."""
        out = [np.ones(1)]
        for t in range(self.horizon):
            rows, probs, nexts, _, effective = self._moves[t]
            chosen = effective[np.arange(len(actions[t])), actions[t]]
            taken = chosen[rows // 16] == rows % 16
            out.append(np.bincount(nexts[taken], (out[t][rows // 16] * probs)[taken],
                                   minlength=len(self.layers[t + 1])))
        return out

    def action_use(self) -> Dict[str, float]:
        """Expected number of times the optimal policy uses each action per episode."""
        if not self.values:
            self.solve()
        use = dict.fromkeys(("build", "green", "research", "move"), 0.0)
        for t, w in enumerate(self.visits(self._best)[:-1]):
            chosen = np.take_along_axis(self._moves[t][4], self._best[t][:, None], 1)[:, 0]
            for name in use:
                use[name] += float(w @ np.array([getattr(ALL_ACTIONS[a], name) for a in chosen]))
        return use

    def agreement(self, action_of: ActionOf, epsilon: float = 1e-6) -> Dict[str, float]:
        """Share of states where the policy picks the optimal action.

        Actions with the same effect count as equal.
        """
        if not self.values:
            self.solve()
        actions = self._actions(action_of)
        visits = self.visits(self._best)
        n = agree = ties = 0
        weighted = 0.0
        for t in range(self.horizon):
            i = np.arange(len(actions[t]))
            effective = self._moves[t][4]
            same = effective[i, actions[t]] == effective[i, self._best[t]]
            gap = self._v[t] - self._q(t, self._v[t + 1])[i, actions[t]]
            n += len(i)
            agree += int(same.sum())
            weighted += float(visits[t][same].sum())
            ties += int((~same & (gap <= epsilon)).sum())
        return {
            "n_decision_states": float(n),
            "agree_unweighted": agree / n,
            "agree_occupancy_weighted": weighted / self.horizon,
            "n_disagreements": float(n - agree),
            "near_tie_share": ties / (n - agree) if n > agree else float("nan"),
            "epsilon": epsilon,
        }


def build(config_path: str | Path, horizon: Optional[int] = None) -> ReducedDP:
    return ReducedDP(DPImpl(load_config(Path(config_path))), horizon=horizon)
