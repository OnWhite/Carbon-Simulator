import numpy as np

from Carbon_simulator.foundation.base.base_component import (
    BaseComponent,
    component_registry,
)

# Share of the total certificate budget released per year, in percent.
YEARLY_SCHEDULES = {
    "decreasing": (16, 16, 14, 12, 10, 10, 8, 6, 4, 4),
    "convex": (6, 8, 10, 12, 14, 14, 12, 10, 8, 6),
}
FIRM_RULES = ("None", "grandfathering_e", "grandfathering_ml")


@component_registry.add
class CarbonRedistribution(BaseComponent):
    name = "CarbonRedistribution"
    required_entities = ["Carbon_idx", "Carbon_project"]
    agent_subclasses = ["BasicMobileAgent", "BasicPlanner"]

    """
    Required methods for implementing components
    --------------------------------------------
    """

    def __init__(
            self,
            *base_component_args,
            planner_mode="inactive",
            fixed_punishment=100,
            total_idx=200,
            max_year_percent=100,
            alloc_arr=None,
            years_predefined=None,
            agents_predefined=None,
            env_idx_percent=0.1,
            banking=False,

            **base_component_kwargs
    ):
        super().__init__(*base_component_args, **base_component_kwargs)

        self.planner_mode = planner_mode
        assert self.planner_mode in ["inactive", "active"]

        self.total_idx = float(total_idx)
        assert self.total_idx >= 1

        self.env_idx_percent = float(env_idx_percent)
        assert 0 <= env_idx_percent <= 1
        # Explicit schedule: one (certificates per firm, green permits) row a year.
        self.alloc_arr = alloc_arr
        # True: unused certificates carry over to the next year.
        # False: they expire when the new allocation arrives.
        self.banking = bool(banking)

        self.step_count = 0

        # Learned government: None (or 0) lets it choose the penalty, 0 to 100.
        # Fixed government: the penalty itself, where 0 means no enforcement.
        self.fixed_punishment = int(fixed_punishment or 0)
        assert self.fixed_punishment >= 0

        self.max_year_percent = int(max_year_percent)
        assert 0 <= self.max_year_percent <= 100

        self.years_predefined = str(years_predefined)
        self.agents_predefined = str(agents_predefined)
        if self.planner_mode == "inactive":
            self._check_schedule()

        self.log = []

    def _check_schedule(self):
        """Reject an unusable fixed schedule now instead of mid-episode."""
        n_years = -(-self.episode_length // self.period)
        if self.agents_predefined not in FIRM_RULES:
            raise ValueError(
                f"agents_predefined must be one of {FIRM_RULES}, got {self.agents_predefined!r}")
        if self.years_predefined == "flat":
            return
        if self.years_predefined == "table":
            covered = len(self.alloc_arr or ())
        elif self.years_predefined in YEARLY_SCHEDULES:
            covered = len(YEARLY_SCHEDULES[self.years_predefined])
        else:
            raise ValueError(
                "a fixed government needs years_predefined to be 'flat', 'table' or one of "
                f"{tuple(YEARLY_SCHEDULES)}, got {self.years_predefined!r}")
        if covered < n_years:
            raise ValueError(
                f"schedule {self.years_predefined!r} covers {covered} years, "
                f"but the episode has {n_years}")

    def _scheduled_allocation(self, year):
        """(certificates per firm, green permits) for one year of a fixed schedule."""
        if self.years_predefined == "table":
            per_firm, permits = self.alloc_arr[year]
            return [per_firm] * self.n_agents, permits

        if self.years_predefined == "flat":
            percent = 100 * self.period / self.episode_length
        else:
            percent = YEARLY_SCHEDULES[self.years_predefined][year]
        year_idx = self.total_idx * percent / 100
        pool = year_idx * (1 - self.env_idx_percent)

        firms = list(self.world.agents)
        if self.agents_predefined == "None":
            weights = [1] * self.n_agents
        else:
            # Grandfathering: larger emitters get more. For five firms the
            # weights are 7, 6, 5, 4, 3, as in the original implementation.
            weights = [self.n_agents + 2 - rank for rank in range(self.n_agents)]
            if self.agents_predefined == "grandfathering_e":
                size = lambda a: a.state["Last_emission"]
            else:
                size = lambda a: a.state["Manufacture_volume"] / a.state["Carbon_emission_rate"]
            firms.sort(key=size, reverse=True)

        certificates = [0] * self.n_agents
        for agent, weight in zip(firms, weights):
            certificates[agent.idx] = self._whole(agent.idx, pool * weight / sum(weights))
        return certificates, self._whole("permits", year_idx * self.env_idx_percent)

    def _whole(self, account, amount):
        """Round down, but carry the fraction to next year instead of losing it.

        Otherwise the cap would depend on how a schedule happens to round.
        """
        owed = self._fractions.get(account, 0.0) + amount
        whole = int(owed + 1e-9)
        self._fractions[account] = owed - whole
        return whole

    def _hand_out(self):
        """Give each firm its new certificates, on top of banked ones if allowed."""
        for agent in self.world.agents:
            new = self.world.planner.state["mobile_idx"][agent.idx]
            inventory, escrow = agent.state["inventory"], agent.state["escrow"]
            # A shortfall was already punished at year end, so it is not carried.
            carried = max(0, inventory["Carbon_idx"] + escrow["Carbon_idx"]) if self.banking else 0
            inventory["Carbon_idx"] = new + carried
            escrow["Carbon_idx"] = 0
            inventory["Startidx"] = new
            agent.state["Startidx"] = new

    def get_n_actions(self, agent_cls_name):
        """This component is passive: it does not add any actions."""
        if agent_cls_name == "BasicPlanner":
            if self.planner_mode == "active":
                ### Action space ###
                # select percentage from 0 to 100
                return [
                    ("Carbon_{:03d}".format(int(r)), 101)
                    for r in range(self.n_agents + 2)
                ]
        return 0

    def get_additional_state_fields(self, agent_cls_name):
        """This component does not add any state fields."""
        if agent_cls_name == "BasicMobileAgent":
            return {"Cum_Punishment": 0, "Startidx": 0, "env_idx": 0}
        if agent_cls_name == "BasicPlanner":
            return {"punishment": 0,
                    "year_num": 0,
                    "env_idx": [0 * self._episode_length / self.period],
                    "mobile_idx": [[0 * self._episode_length / self.period] * self.n_agents],
                    "average_Er": 1
                    }
        raise NotImplementedError

    def component_step(self):

        world = self.world
        world.planner.state["year_num"] = self.world.timestep // self.period
        for agent in self.world.agents:
            agent.state["Startidx"] = 0
            agent.state["Cum_Punishment"] = 0
            agent.state["env_idx"] = 0

        # divided idx at start of years # when does this start counting at 0 or at 1?
        if (world.timestep - 1) % self.period == 0:
            if self.planner_mode == "active":
                idx_action = []
                total_percent = 0
                for i in range(self.n_agents + 2):
                    # 0 - 100
                    planner_action = self.world.planner.get_component_action(
                        self.name, "Carbon_{:03d}".format(int(i))
                    )
                    if i == self.n_agents:
                        # world.planner.state["env_idx"] = planner_action
                        # total percent the idx_actions are sub percentages of this
                        total_percent = planner_action
                    elif i == self.n_agents + 1:
                        world.planner.state[
                            "punishment"] = self.fixed_punishment if self.fixed_punishment else planner_action

                    else:
                        # world.planner.state["mobile_idx"][i] = planner_action
                        idx_action.append(planner_action)

                '''if sum(idx_action) > world.planner.state["remained_idx"]:
                    idx_action = [ia * int(world.planner.state["remained_idx"]) // sum(idx_action) for ia in idx_action]'''

                # world.planner.state["env_idx"] = idx_action[-1]
                # env_idx = 10% of this year total idx, this year total idx = self.total_idx * total_percent/100
                year_idx = self.total_idx * total_percent / 100

                world.planner.state["env_idx"] = int(year_idx * self.env_idx_percent)
                for i in range(self.n_agents):
                    # mobile_idx = idx_action[i] // sum(idx_action) * 0.9 * this year total idx
                    if sum(idx_action):
                        world.planner.state["mobile_idx"][i] = int(
                            year_idx * (1 - self.env_idx_percent) * idx_action[i] / sum(idx_action))
                    else:
                        world.planner.state["mobile_idx"][i] = int(
                            year_idx * (1 - self.env_idx_percent) / self.n_agents)

                world.planner.state["remained_idx"] -= (
                    self.world.planner.state["env_idx"]
                    + sum(self.world.planner.state["mobile_idx"][:self.n_agents]))
                self._hand_out()

            elif self.planner_mode == "inactive":
                certificates, permits = self._scheduled_allocation(
                    (world.timestep - 1) // self.period)
                world.planner.state["mobile_idx"] = certificates
                world.planner.state["env_idx"] = permits
                world.planner.state["remained_idx"] -= permits + sum(certificates)
                self._hand_out()
                for agent in world.agents:
                    agent.state["Last_emission"] = 0

            else:
                assert self.planner_mode in ["inactive", "active"]

            # Decided Punishment
            assert world.planner.state["punishment"] >= 0

            # Divide Carbon_idx to env
            assert world.planner.state["env_idx"] >= 0

            # layout the Carbon_project
            '''world.maps.set("Carbon_project", np.zeros(world.world_size))
            world.maps.set("Carbon_projectSourceBlock", np.zeros(world.world_size))'''
            empty = world.maps.empty
            project_num = 0
            n_tries = 0
            while project_num < world.planner.state["env_idx"]:
                n_tries += 1
                if n_tries > 200:
                    raise TimeoutError
                r = np.random.randint(world.world_size[0])
                c = np.random.randint(world.world_size[1])
                if empty[r, c]:
                    world.maps.set_point("Carbon_project", r, c, 1)
                    world.maps.set_point("Carbon_projectSourceBlock", r, c, 1)
                    empty = world.maps.empty
                    project_num += 1

            self.log.append({
                "env_idx": world.planner.state["env_idx"],
                "punishment": world.planner.state["punishment"],
                "mobile_idx": list(world.planner.state["mobile_idx"]),
                "settlement_idx": self.world.planner.state["settlement_idx"].copy(),
            })
        else:
            self.log.append([])

    def settle_year(self):
        """Charge firms for uncovered emissions at the end of each year.

        The scenario calls this after every component has acted. Settling in
        component_step would come before the last production step of the year
        and leave its emissions unpunished.
        """
        world = self.world
        if world.timestep % self.period != 0:
            return
        planner = world.planner.state
        for agent in world.agents:
            shortfall = max(0.0, -agent.state["inventory"]["Carbon_idx"])
            penalty = planner["punishment"] * shortfall
            agent.state["inventory"]["Coin"] -= penalty
            agent.state["endogenous"]["Costs"] += penalty
            agent.state["Cum_Punishment"] += penalty
            planner["settlement_idx"][agent.idx] += shortfall

        planner["average_Er"] = sum(
            agent.state["Carbon_emission_rate"] for agent in world.agents) / world.n_agents
        assert 0 <= planner["average_Er"] <= 1
        self.log.append({"settlement_idx": planner["settlement_idx"].copy()})

    def generate_observations(self):
        """This component does not add any observations."""
        obs_dict = dict()
        for agent in self.world.agents:
            obs_dict[agent.idx] = {
                "year_num": self.world.planner.state["year_num"],
                "average_Er": self.world.planner.state["average_Er"],
            }
        '''
        obs_dict[self.world.planner.idx] = {
            "punishment": self.world.planner.state["punishment"],
            "year_num": self.world.planner.state["year_num"],
            "env_idx": self.world.planner.state["env_idx"],
            "mobile_idx": self.world.planner.state["mobile_idx"],
            "agents_volume": [agent.state["Manufacture_volume"] for agent in self.world.agents],
            "settlement_idx": self.world.planner.state["settlement_idx"],
        }
        '''
        obs_dict[self.world.planner.idx] = {
            "punishment": self.world.planner.state["punishment"],
            "year_num": self.world.planner.state["year_num"],
            "env_idx": self.world.planner.state["env_idx"],
            "mobile_idx": self.world.planner.state["mobile_idx"],
            "agents_Research_ability": [agent.state["Research_ability"] for agent in self.world.agents],
            "agents_volume": [agent.state["Manufacture_volume"] for agent in self.world.agents],
            "agents_emission_rate": [agent.state["Carbon_emission_rate"] for agent in self.world.agents],
            "settlement_idx": self.world.planner.state["settlement_idx"],
            "remained_idx": self.world.planner.state["remained_idx"],
            "average_Er": self.world.planner.state["average_Er"],
        }

        return obs_dict

    def generate_masks(self, completions=0):
        """Passive component. Masks are empty."""
        masks = {}
        if self.planner_mode == "inactive":
            masks = {}
        elif self.planner_mode == "active":
            masks = super().generate_masks(completions=completions)
            total_head = "Carbon_{:03d}".format(self.n_agents)
            penalty_head = "Carbon_{:03d}".format(self.n_agents + 1)
            decides_now = self.world.timestep % self.period == 0
            for k, v in masks[self.world.planner.idx].items():
                # Entry j stands for the value j + 1: the value 0 is the NO-OP,
                # which the environment adds in front and always allows.
                limit = 100
                if not decides_now or (k == penalty_head and self.fixed_punishment):
                    limit = 0
                elif k == total_head:
                    remaining = 100 * self.world.planner.state["remained_idx"] / self.total_idx
                    limit = max(0, min(int(remaining + 1e-9), self.max_year_percent))
                mask = np.zeros_like(v)
                mask[:limit] = 1
                masks[self.world.planner.idx][k] = mask
        else:
            assert self.planner_mode in ["inactive", "active"]
        return masks

    def additional_reset_steps(self):

        world = self.world
        self._fractions = {}

        # A learned penalty replaces this before the first production step.
        world.planner.state["punishment"] = self.fixed_punishment
        world.planner.state["year_num"] = 0

        world.planner.state["remained_idx"] = float(self.total_idx)
        world.planner.state["total_idx"] = float(self.total_idx)
        world.planner.state["settlement_idx"] = np.zeros(self.n_agents)

        self.log = []

        world.planner.state["average_Er"] = 1

        world.planner.state["env_idx"] = 0

        world.planner.state["mobile_idx"] = [0] * self.n_agents
        for agent in world.agents:
            agent.state["endogenous"]["Costs"] = 0.0
            agent.state["endogenous"]["Revenue"] = 0.0

    def get_dense_log(self):
        return self.log
