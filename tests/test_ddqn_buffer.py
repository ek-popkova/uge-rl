"""DDQN replay buffer on hand-built transitions (no environment is created)."""

from __future__ import annotations

import numpy as np
import pytest

from ddqn.buffer import ReplayBuffer


def _obs(v: float) -> np.ndarray:
    """A (5, 5) observation filled with ``v``, so a stored row identifies its transition."""
    return np.full((5, 5), v, dtype=np.float32)


def _fill(buf: ReplayBuffer, n: int, start: int = 0) -> None:
    for k in range(start, start + n):
        buf.add(_obs(k), k % 5, float(k), _obs(k + 0.5), terminated=(k % 3 == 0))


def test_add_stores_flattened_transition():
    buf = ReplayBuffer(4)
    buf.add(_obs(1.0), 3, -20.0, _obs(2.0), terminated=True)
    assert len(buf) == 1 and buf.pos == 1
    assert buf.obs.shape == (4, 25)
    np.testing.assert_array_equal(buf.obs[0], np.full(25, 1.0, np.float32))
    np.testing.assert_array_equal(buf.next_obs[0], np.full(25, 2.0, np.float32))
    assert buf.actions[0] == 3 and buf.rewards[0] == -20.0 and buf.terminated[0] == 1.0


def test_already_flat_observation_is_accepted():
    buf = ReplayBuffer(2)
    buf.add(np.arange(25, dtype=np.float32), 0, 0.0, np.zeros(25), terminated=False)
    np.testing.assert_array_equal(buf.obs[0], np.arange(25, dtype=np.float32))


def test_truncation_is_not_stored_as_terminal():
    # The trainer passes `terminated` only; a time-limit end (terminated=False, truncated=True) must keep
    # terminated = 0 so the TD target bootstraps from next_obs.
    buf = ReplayBuffer(2)
    buf.add(_obs(0), 1, 0.5, _obs(1), terminated=False)
    assert buf.terminated[0] == 0.0


def test_circular_overwrite_keeps_newest():
    buf = ReplayBuffer(3)
    _fill(buf, 5)  # transitions 0..4; 0 and 1 are overwritten by 3 and 4
    assert len(buf) == 3 and buf.pos == 2
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0]
    np.testing.assert_array_equal(buf.obs[0], np.full(25, 3.0, np.float32))  # slot 0 now holds transition 3
    np.testing.assert_array_equal(buf.next_obs[0], np.full(25, 3.5, np.float32))


def test_sample_returns_consistent_rows_and_dtypes():
    buf = ReplayBuffer(10)
    _fill(buf, 7)
    batch = buf.sample(32, np.random.default_rng(0))
    assert batch.obs.shape == (32, 25) and batch.next_obs.shape == (32, 25)
    assert batch.obs.dtype == np.float32 and batch.actions.dtype == np.int64
    assert batch.rewards.dtype == np.float32 and batch.terminated.dtype == np.float32
    # every sampled row belongs to one stored transition: obs value k, next_obs k + 0.5, reward k, action k % 5
    k = batch.obs[:, 0]
    np.testing.assert_array_equal(batch.next_obs[:, 0], k + 0.5)
    np.testing.assert_array_equal(batch.rewards, k)
    np.testing.assert_array_equal(batch.actions, k.astype(np.int64) % 5)
    np.testing.assert_array_equal(batch.terminated, (k.astype(np.int64) % 3 == 0).astype(np.float32))
    assert set(k.tolist()) <= set(range(7))  # never samples an unfilled slot


def test_sample_is_deterministic_for_a_seeded_generator():
    buf = ReplayBuffer(50)
    _fill(buf, 50)
    a = buf.sample(16, np.random.default_rng(123))
    b = buf.sample(16, np.random.default_rng(123))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_state_dict_round_trip_resumes_exactly():
    # An uninterrupted buffer and one restored from a checkpoint must give identical samples and writes.
    ref = ReplayBuffer(8)
    _fill(ref, 11)  # wrapped around once
    rng_ref = np.random.default_rng(7)
    ref.sample(4, rng_ref)

    restored = ReplayBuffer(8)
    restored.load_state_dict(ref.state_dict())
    rng_res = np.random.default_rng(7)
    rng_res.bit_generator.state = rng_ref.bit_generator.state  # the trainer saves its rng state the same way

    _fill(ref, 3, start=100)
    _fill(restored, 3, start=100)
    assert (ref.pos, ref.size) == (restored.pos, restored.size)
    for x, y in zip(ref.sample(16, rng_ref), restored.sample(16, rng_res)):
        np.testing.assert_array_equal(x, y)


def test_state_dict_partial_buffer_round_trip():
    ref = ReplayBuffer(10)
    _fill(ref, 4)
    restored = ReplayBuffer(10)
    restored.load_state_dict(ref.state_dict())
    assert (restored.pos, restored.size) == (4, 4)
    np.testing.assert_array_equal(restored.obs, ref.obs)


def test_load_rejects_wrong_capacity():
    buf = ReplayBuffer(4)
    _fill(buf, 2)
    with pytest.raises(ValueError, match="mismatch"):
        ReplayBuffer(5).load_state_dict(buf.state_dict())


@pytest.mark.parametrize("bad", [-1, 5])
def test_invalid_action_raises(bad):
    buf = ReplayBuffer(2)
    with pytest.raises(ValueError, match="action"):
        buf.add(_obs(0), bad, 0.0, _obs(0), False)


def test_wrong_observation_shape_raises():
    buf = ReplayBuffer(2)
    with pytest.raises(ValueError):
        buf.add(np.zeros((4, 5)), 0, 0.0, np.zeros((5, 5)), False)


def test_sample_from_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        ReplayBuffer(2).sample(1, np.random.default_rng(0))


def test_invalid_capacity_raises():
    with pytest.raises(ValueError):
        ReplayBuffer(0)
