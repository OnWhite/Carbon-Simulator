"""The network must give the same answers in training as it does in play."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ray")

from gymnasium.spaces import Box, Dict, Discrete

from rllib.torch_models import ConvRnn

STEPS = 20
SHAPES = {"world-map": (11, 11, 6), "world-idx_map": (11, 11, 3), "time": (1,), "flat": (13,), "action_mask": (7,)}


@pytest.fixture
def network():
    torch.manual_seed(0)
    space = Dict({k: Box(-np.inf, np.inf, shape) for k, shape in SHAPES.items()})
    settings = {"input_emb_vocab": 20, "idx_emb_dim": 5, "num_conv": 2, "num_fc": 2, "cell_size": 32}
    return ConvRnn(space, Discrete(7), 7, {"custom_model_config": settings}, "test")


def episode(seed):
    rng = np.random.default_rng(seed)
    obs = {k: rng.normal(size=(STEPS, *shape)) for k, shape in SHAPES.items()}
    obs["world-idx_map"] = rng.integers(0, 6, size=(STEPS, *SHAPES["world-idx_map"]))
    obs["action_mask"] = np.ones((STEPS, 7))
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in obs.items()}


@pytest.mark.parametrize("n_episodes", [1, 2, 5])
def test_training_batches_match_step_by_step_play(network, n_episodes):
    episodes = [episode(i) for i in range(n_episodes)]
    logits, values, memories = [], [], []
    with torch.no_grad():
        for obs in episodes:
            memory = [x[None] for x in network.get_initial_state()]
            for t in range(STEPS):
                out, memory = network.forward(
                    {"obs": {k: v[t:t + 1] for k, v in obs.items()}},
                    [m.reshape(1, -1) for m in memory], torch.tensor([1]))
                logits.append(out)
                values.append(network.value_function())
            memories.append(memory[0].reshape(1, -1))
        zeros = torch.zeros(n_episodes, network.cell_size)
        batch = {k: torch.cat([obs[k] for obs in episodes]) for k in SHAPES}
        out, memory = network.forward({"obs": batch}, [zeros, zeros], torch.tensor([STEPS] * n_episodes))
        assert torch.allclose(out, torch.cat(logits), atol=1e-5)
        assert torch.allclose(network.value_function(), torch.cat(values), atol=1e-5)
        assert torch.allclose(memory[0], torch.cat(memories), atol=1e-5)
