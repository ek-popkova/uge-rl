"""Uniform experience replay buffer for Double DQN.

A fixed-size circular buffer of transitions ``(obs, action, reward, next_obs, terminated)`` stored in
pre-allocated numpy arrays. When it is full, the oldest transition is overwritten.

Design decisions (see ``DDQN_trace/TRACE.md`` for the reasoning):

* Only ``terminated`` is stored, never ``done = terminated or truncated``. A time-limit truncation is not
  a terminal state, so the TD target must still bootstrap from ``next_obs`` (docs/evaluation_protocol.md,
  section 1). The buffer cannot even represent "done because of the time limit", so the trainer cannot
  get this wrong by accident.
* ``next_obs`` is stored explicitly (not recovered from the next slot), because after an episode ends the
  next slot holds the first observation of a NEW episode, and in a circular buffer the slot after the
  newest transition is the oldest one.
* Observations are stored flattened to ``OBS_DIM = 25`` float32 features (``common.networks.flatten_obs``),
  exactly what the Q-network consumes.
* The buffer owns no randomness. ``sample`` takes the trainer's ``np.random.Generator`` (seeded from the
  run seed, CLAUDE.md rule 12 / ``common.seeding`` rule 3), whose state the trainer saves for ``--resume``.
* ``state_dict`` / ``load_state_dict`` save the filled part and the write position, so a resumed run
  samples exactly the same batches as an uninterrupted one.
* Sampling is uniform WITH replacement (as in the original DQN and in SB3): cheap, and with
  ``batch_size << size`` duplicates are rare and harmless.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from common.actions import N_ACTIONS
from common.networks import OBS_DIM, flatten_obs


class Batch(NamedTuple):
    """A sampled mini-batch (numpy arrays; the trainer converts them to torch tensors)."""

    obs: np.ndarray  # (B, OBS_DIM) float32
    actions: np.ndarray  # (B,) int64
    rewards: np.ndarray  # (B,) float32
    next_obs: np.ndarray  # (B, OBS_DIM) float32
    terminated: np.ndarray  # (B,) float32, 1.0 only for a real terminal state (crash), 0.0 otherwise


class ReplayBuffer:
    """Fixed-capacity circular replay buffer with uniform sampling."""

    def __init__(self, capacity: int, obs_dim: int = OBS_DIM) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.pos = 0  # index of the next write
        self.size = 0  # number of valid transitions (<= capacity)

    def __len__(self) -> int:
        return self.size

    def _as_flat(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape == (self.obs_dim,):
            return arr
        flat = flatten_obs(arr)  # raises on a wrong shape
        if flat.shape != (self.obs_dim,):
            raise ValueError(f"expected one observation of {self.obs_dim} features, got shape {arr.shape}")
        return flat

    def add(self, obs: Any, action: int, reward: float, next_obs: Any, terminated: bool) -> None:
        """Store one transition. Pass ``terminated`` from ``env.step``, NOT ``terminated or truncated``."""
        a = int(action)
        if not 0 <= a < N_ACTIONS:
            raise ValueError(f"action must be in 0..{N_ACTIONS - 1}, got {action}")
        i = self.pos
        self.obs[i] = self._as_flat(obs)
        self.next_obs[i] = self._as_flat(next_obs)
        self.actions[i] = a
        self.rewards[i] = float(reward)
        self.terminated[i] = 1.0 if terminated else 0.0
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> Batch:
        """Uniform sample with replacement, using the caller's generator (its state belongs to the trainer)."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        idx = rng.integers(0, self.size, size=batch_size)
        return Batch(
            obs=self.obs[idx],
            actions=self.actions[idx],
            rewards=self.rewards[idx],
            next_obs=self.next_obs[idx],
            terminated=self.terminated[idx],
        )

    # -- resume -----------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Filled part of the arrays plus the write position (copies; safe to pickle with ``torch.save``)."""
        n = self.size
        return {
            "capacity": self.capacity,
            "obs_dim": self.obs_dim,
            "pos": self.pos,
            "size": n,
            "obs": self.obs[:n].copy(),
            "next_obs": self.next_obs[:n].copy(),
            "actions": self.actions[:n].copy(),
            "rewards": self.rewards[:n].copy(),
            "terminated": self.terminated[:n].copy(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Inverse of ``state_dict``; the capacity and observation size must match this buffer."""
        if int(state["capacity"]) != self.capacity or int(state["obs_dim"]) != self.obs_dim:
            raise ValueError(
                f"buffer shape mismatch: saved capacity={state['capacity']}, obs_dim={state['obs_dim']}; "
                f"this buffer capacity={self.capacity}, obs_dim={self.obs_dim}"
            )
        n = int(state["size"])
        pos = int(state["pos"])
        if not 0 <= n <= self.capacity or not 0 <= pos < self.capacity or (n < self.capacity and pos != n):
            raise ValueError(f"inconsistent buffer state: size={n}, pos={pos}, capacity={self.capacity}")
        for name in ("obs", "next_obs", "actions", "rewards", "terminated"):
            arr = getattr(self, name)
            arr[:] = 0
            arr[:n] = state[name]
        self.size, self.pos = n, pos
