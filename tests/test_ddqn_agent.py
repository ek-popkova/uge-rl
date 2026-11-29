"""DDQN agent on hand-built networks and observations (fast), plus one real-env evaluation (slow)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from common.actions import N_ACTIONS
from common.networks import expected_parameters
from common.seeding import set_global_seeds
from common.train_config import DDQNConfig
from ddqn.agent import DDQNAgent

OBS_BATCH = np.random.default_rng(0).normal(size=(16, 5, 5)).astype(np.float32)


def _rigged_agent(best: int) -> DDQNAgent:
    """An agent whose Q-values are 0 for every action except ``best`` (5.0), for every observation."""
    agent = DDQNAgent()
    last = agent.q_net[-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
        last.bias[best] = 5.0
    return agent


def test_parameter_count_matches_shared_network():
    agent = DDQNAgent.from_config(DDQNConfig())
    assert agent.n_parameters() == 73_733 == expected_parameters(25, N_ACTIONS, (256, 256))


@pytest.mark.parametrize("best", range(N_ACTIONS))
def test_greedy_action_is_argmax_of_q(best):
    agent = _rigged_agent(best)
    assert agent.act(OBS_BATCH[0], deterministic=True) == best
    q = agent.q_values(OBS_BATCH)
    assert q.shape == (16, N_ACTIONS)
    np.testing.assert_array_equal(q.argmax(axis=1), np.full(16, best))


def test_tie_goes_to_lowest_action_index():
    agent = DDQNAgent()
    with torch.no_grad():
        agent.q_net[-1].weight.zero_()
        agent.q_net[-1].bias.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]))
    assert agent.act(OBS_BATCH[0]) == 1


def test_act_returns_python_int_and_accepts_flat_and_float64():
    agent = _rigged_agent(3)
    for obs in (OBS_BATCH[0], OBS_BATCH[0].reshape(25), OBS_BATCH[0].astype(np.float64)):
        a = agent.act(obs)
        assert type(a) is int and a == 3


def test_act_rejects_a_batch_and_bad_shapes():
    agent = DDQNAgent()
    with pytest.raises(ValueError, match="single observation"):
        agent.act(OBS_BATCH)
    with pytest.raises(ValueError):
        agent.act(np.zeros((4, 5)))


def test_deterministic_act_is_deterministic():
    set_global_seeds(0)
    agent = DDQNAgent()
    first = [agent.act(o) for o in OBS_BATCH]
    assert [agent.act(o) for o in OBS_BATCH] == first


def test_epsilon_zero_explore_equals_greedy():
    agent = _rigged_agent(4)
    agent.epsilon = 0.0
    assert all(agent.act(o, deterministic=False) == 4 for o in OBS_BATCH)


def test_epsilon_one_is_uniform_random_and_seeded():
    agent = _rigged_agent(4)
    agent.epsilon = 1.0
    agent.rng = np.random.default_rng(5)
    actions = [agent.act(OBS_BATCH[0], deterministic=False) for _ in range(500)]
    counts = np.bincount(actions, minlength=N_ACTIONS)
    assert counts.min() > 70  # 100 expected per action; all five are explored
    agent.rng = np.random.default_rng(5)
    assert [agent.act(OBS_BATCH[0], deterministic=False) for _ in range(500)] == actions


def test_deterministic_ignores_epsilon():
    agent = _rigged_agent(2)
    agent.epsilon = 1.0
    assert all(agent.act(o, deterministic=True) == 2 for o in OBS_BATCH)


def test_same_seed_same_initialization():
    set_global_seeds(3)
    a = DDQNAgent()
    set_global_seeds(3)
    b = DDQNAgent()
    np.testing.assert_array_equal(a.q_values(OBS_BATCH), b.q_values(OBS_BATCH))


def test_save_load_round_trip_gives_identical_q_and_actions(tmp_path):
    set_global_seeds(1)
    agent = DDQNAgent()
    path = tmp_path / "final.pt"
    agent.save(str(path))

    set_global_seeds(2)  # different init, then overwritten by load
    other = DDQNAgent()
    other.load(str(path))
    np.testing.assert_array_equal(other.q_values(OBS_BATCH), agent.q_values(OBS_BATCH))

    rebuilt = DDQNAgent.from_checkpoint(str(path))
    np.testing.assert_array_equal(rebuilt.q_values(OBS_BATCH), agent.q_values(OBS_BATCH))
    assert [rebuilt.act(o) for o in OBS_BATCH] == [agent.act(o) for o in OBS_BATCH]


def test_load_rejects_other_architecture_and_foreign_files(tmp_path):
    path = tmp_path / "small.pt"
    DDQNAgent(hidden_sizes=(32, 32)).save(str(path))
    with pytest.raises(ValueError, match="architecture"):
        DDQNAgent().load(str(path))
    foreign = tmp_path / "foreign.pt"
    torch.save({"seed": 0}, foreign)
    with pytest.raises(ValueError, match="not a DDQN agent checkpoint"):
        DDQNAgent.from_checkpoint(str(foreign))


def test_agent_is_light_and_picklable():
    # validate() sends the agent to worker processes: it must pickle and carry no buffer or optimizer.
    agent = _rigged_agent(1)
    clone = pickle.loads(pickle.dumps(agent))
    np.testing.assert_array_equal(clone.q_values(OBS_BATCH), agent.q_values(OBS_BATCH))
    assert set(vars(agent)) == {"hidden_sizes", "activation", "device", "q_net", "epsilon", "rng"}
    assert len(pickle.dumps(agent)) < 400_000  # ~295 kB of float32 weights


def test_video_registry_loads_ddqn(tmp_path):
    from scripts.record_video import load_agent

    path = tmp_path / "final.pt"
    _rigged_agent(3).save(str(path))
    assert load_agent("ddqn", str(path)).act(OBS_BATCH[0]) == 3


@pytest.mark.slow
def test_agent_runs_through_the_evaluation_pipeline():
    # A rigged agent that always brakes (SLOWER) must reproduce the `slower` baseline: never crashes, 20 m/s.
    from common.actions import ACTION_INDEX
    from common.evaluate import evaluate

    agent = _rigged_agent(ACTION_INDEX["SLOWER"])
    df = evaluate(agent, condition="main", reward="balanced", seeds=[10000, 10001], workers=1)
    assert len(df) == 2
    assert not df["crashed"].any()
    assert (df["act_SLOWER"] == df["length"]).all()
