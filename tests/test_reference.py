import pytest

import rllib.experiments as ex
from rllib.evaluation import eval_seeds
from rllib.reference import score


@pytest.fixture(scope="module")
def results():
    config = ex.plan_runs("tune2")[0][1]
    return {name: score(config["env"], name, eval_seeds(3, "tune")) for name in ("stay_in_cap", "research_first")}


def test_rules_stay_within_the_cap(results):
    for r in results.values():
        assert r["uncovered_emissions"] == 0 and r["penalties"] == 0
        assert r["emissions"] <= r["certificates_issued"]


def test_research_pays_off(results):
    assert results["stay_in_cap"]["research_level"] == 0
    assert results["research_first"]["utility_per_firm"] > 1.3 * results["stay_in_cap"]["utility_per_firm"]


def test_tune2_varies_only_the_learning():
    runs = {d.name[:-5]: c for d, c in ex.plan_runs("tune2") if c["job"]["seed"] == 101}
    reference = runs["passes5"]["env"]
    for name, config in runs.items():
        env = {**config["env"], "energy_warmup_constant": reference["energy_warmup_constant"]}
        assert env == reference, name
        assert config["trainer"]["num_sgd_iter"] == 5
    assert runs["no_warmup"]["env"]["energy_warmup_constant"] == 0
    assert runs["lambda0.995"]["agent_policy"]["lambda"] == 0.995
