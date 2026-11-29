"""Double DQN agent: the Q-network and the policy derived from it.

The agent is deliberately light: it holds ONLY the online Q-network (no target network, no optimizer, no replay
buffer). Those belong to the trainer (``ddqn/train.py``). The agent is what gets validated in worker processes
(``common.evaluate.validate`` pickles it), saved as ``final.pt`` / ``milestone_<p>pct.pt``, timed by the inference
benchmark and loaded by ``scripts/record_video.py``. See ``DDQN_trace/TRACE.md`` (step 2) for the reasoning.

Policy:
* ``act(obs, deterministic=True)``: greedy, ``argmax_a Q(obs, a)`` (evaluation protocol: greedy for DDQN).
  Ties go to the lowest action index (``torch.argmax``), so the policy is a pure function of the weights.
* ``act(obs, deterministic=False)``: epsilon-greedy with the agent's ``epsilon`` and the generator ``rng``. The
  trainer passes its own run-seeded generator, so all exploration randomness lives in one saved object.

Network: ``common.networks.build_action_network`` (25 -> 256 -> 256 -> 5, ReLU), the same builder and size as the
PPO actor (frozen team decision). Weight initialization: PyTorch's default ``nn.Linear`` init, unchanged (the
usual choice for DQN, e.g. SB3); initialization is algorithm-specific by team decision and this is ours.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch import nn

from common.actions import N_ACTIONS
from common.agent_base import Agent
from common.networks import OBS_DIM, build_action_network, count_parameters, flatten_obs

CHECKPOINT_FORMAT = "ddqn-agent-v1"


class DDQNAgent(Agent):
    """Greedy / epsilon-greedy policy over a Q-network."""

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
        device: str = "cpu",
        epsilon: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.activation = str(activation)
        self.device = torch.device(device)
        arch = SimpleNamespace(hidden_sizes=self.hidden_sizes, activation=self.activation)
        self.q_net: nn.Module = build_action_network(arch).to(self.device)
        self.epsilon = float(epsilon)
        self.rng = rng if rng is not None else np.random.default_rng(0)

    @classmethod
    def from_config(cls, cfg: Any, rng: Optional[np.random.Generator] = None) -> "DDQNAgent":
        """Build from a ``DDQNConfig`` (architecture and device come from the shared, frozen fields)."""
        return cls(hidden_sizes=cfg.hidden_sizes, activation=cfg.activation, device=cfg.device, rng=rng)

    @classmethod
    def from_checkpoint(cls, path: str) -> "DDQNAgent":
        """Rebuild an agent from a file written by ``save`` alone (used by ``scripts/record_video.py``)."""
        blob = _read_checkpoint(path)
        agent = cls(hidden_sizes=blob["hidden_sizes"], activation=blob["activation"])
        agent.q_net.load_state_dict(blob["q_net"])
        return agent

    # -- policy ------------------------------------------------------------------------------------
    def obs_to_tensor(self, obs: Any) -> torch.Tensor:
        """``(5, 5)`` / ``(25,)`` -> ``(1, 25)``; ``(B, 5, 5)`` / ``(B, 25)`` -> ``(B, 25)``; float32 on the device."""
        t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        if t.shape[-1] != OBS_DIM:
            t = flatten_obs(t)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        if t.dim() != 2 or t.shape[1] != OBS_DIM:
            raise ValueError(f"expected observations of shape (5, 5), (25,), (B, 5, 5) or (B, 25), got {tuple(np.shape(obs))}")
        return t

    def q_values(self, obs: Any) -> np.ndarray:
        """Q-values for one or a batch of observations, shape ``(B, N_ACTIONS)`` (no gradient)."""
        with torch.inference_mode():
            return self.q_net(self.obs_to_tensor(obs)).cpu().numpy()

    def act(self, obs: Any, deterministic: bool = True) -> int:
        """Greedy action (``deterministic=True``) or epsilon-greedy action, for ONE observation."""
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        x = self.obs_to_tensor(obs)
        if x.shape[0] != 1:
            raise ValueError(f"act expects a single observation, got a batch of {x.shape[0]}")
        with torch.inference_mode():
            return int(torch.argmax(self.q_net(x), dim=1).item())

    # -- bookkeeping -------------------------------------------------------------------------------
    def n_parameters(self) -> int:
        return count_parameters(self.q_net)

    def save(self, path: str) -> None:
        """Weights plus the architecture, so ``from_checkpoint`` needs nothing else."""
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "hidden_sizes": list(self.hidden_sizes),
                "activation": self.activation,
                "q_net": {k: v.detach().cpu() for k, v in self.q_net.state_dict().items()},
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load weights into this agent; the saved architecture must equal this one."""
        blob = _read_checkpoint(path)
        if tuple(blob["hidden_sizes"]) != self.hidden_sizes or blob["activation"] != self.activation:
            raise ValueError(
                f"checkpoint architecture {tuple(blob['hidden_sizes'])}/{blob['activation']} does not match "
                f"this agent {self.hidden_sizes}/{self.activation}"
            )
        self.q_net.load_state_dict(blob["q_net"])


def _read_checkpoint(path: str) -> dict[str, Any]:
    blob = torch.load(path, map_location="cpu", weights_only=True)  # plain tensors / lists / str only
    if not isinstance(blob, dict) or blob.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a DDQN agent checkpoint (expected format {CHECKPOINT_FORMAT!r})")
    return blob
