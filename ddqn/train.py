"""Double DQN training: the algorithm part of a training run (``DDQNTrainer``) and the CLI entry point.

All plumbing (CLI, seeding, envs, logs, validation, checkpoints, resume, run_meta.json) is
``common.training.TrainingRun``; this file supplies only the algorithm:

    python -m ddqn.train --reward balanced --seed 0 [--set lr=0.001] [--resume]

One call of ``collect_and_update(1)`` (``step_granularity = 1``):

1. epsilon from the linear schedule at the current env step; epsilon-greedy action from the online Q-network
   (``DDQNAgent.act(obs, deterministic=False)``, randomness from the trainer's run-seeded generator);
2. ``ctx.step(action)``; store ``(obs, action, reward, next_obs, terminated)`` in the replay buffer
   (``terminated`` only: a time-limit truncation is NOT terminal and bootstraps); ``ctx.reset_episode()`` after
   ``terminated or truncated``;
3. if ``env_step >= learning_starts`` and ``env_step % train_freq == 0``: ``gradient_steps`` updates, each on a
   uniform mini-batch, with the Double DQN target
   ``y = r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a))``, Huber loss, Adam, gradient
   clipping at ``max_grad_norm``; each update is reported with ``ctx.log_update(...)``;
4. every ``target_update_interval`` env steps: target <- tau * online + (1 - tau) * target (tau = 1: hard copy).
"""

from __future__ import annotations

from common.parallel import limit_threads

limit_threads()  # before numpy / torch are imported (CLAUDE.md rule 7)

import copy  # noqa: E402
from typing import Any, Optional, Sequence  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from common.agent_base import Agent  # noqa: E402
from common.training import TrainContext, Trainer, TrainingRun  # noqa: E402
from ddqn.agent import DDQNAgent  # noqa: E402
from ddqn.buffer import Batch, ReplayBuffer  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Pure pieces of the algorithm (tested on hand-computed cases in tests/test_ddqn_trainer.py)
# ---------------------------------------------------------------------------------------------
def linear_epsilon(env_step: int, eps_start: float, eps_end: float, decay_steps: int) -> float:
    """Linear decay from ``eps_start`` at step 0 to ``eps_end`` at ``decay_steps``, constant afterwards."""
    if env_step >= decay_steps:
        return float(eps_end)
    return float(eps_start + (eps_end - eps_start) * env_step / decay_steps)


def double_dqn_targets(
    online: nn.Module,
    target: nn.Module,
    rewards: torch.Tensor,
    next_obs: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """``r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a))`` (no gradient).

    The online network SELECTS the next action, the target network EVALUATES it (van Hasselt et al., 2016).
    ``terminated`` is 1 only for a crash; a truncated transition has ``terminated = 0`` and bootstraps.
    """
    with torch.no_grad():
        next_actions = online(next_obs).argmax(dim=1, keepdim=True)
        next_q = target(next_obs).gather(1, next_actions).squeeze(1)
        return rewards + gamma * (1.0 - terminated) * next_q


def soft_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    """``target <- tau * online + (1 - tau) * target``; ``tau = 1`` is an exact hard copy."""
    with torch.no_grad():
        for t, o in zip(target.parameters(), online.parameters()):
            if tau >= 1.0:
                t.copy_(o)
            else:
                t.mul_(1.0 - tau).add_(o, alpha=tau)


# ---------------------------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------------------------
class DDQNTrainer(Trainer):
    """Double DQN on one env; see the module docstring."""

    step_granularity = 1

    def __init__(self, ctx: TrainContext) -> None:
        super().__init__(ctx)
        cfg = ctx.cfg
        self.cfg = cfg
        # All exploration and replay-sampling randomness: one generator from the run seed (common/seeding.py rule 3).
        self.rng = np.random.default_rng(ctx.seed)
        # The harness called set_global_seeds(seed) before building the trainer, so the init is reproducible.
        self.agent = DDQNAgent.from_config(cfg, rng=self.rng)
        self.q_net = self.agent.q_net
        self.target_net = copy.deepcopy(self.q_net)
        self.target_net.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.eps_decay_steps = cfg.eps_decay_steps(ctx.budget.total_env_steps)
        self.n_updates = 0
        self.device = self.agent.device

    # -- schedule ----------------------------------------------------------------------------------
    def epsilon(self, env_step: int) -> float:
        return linear_epsilon(env_step, self.cfg.eps_start, self.cfg.eps_end, self.eps_decay_steps)

    # -- one env step at a time ---------------------------------------------------------------------
    def collect_and_update(self, n_env_steps: int) -> None:
        ctx, cfg = self.ctx, self.cfg
        for _ in range(n_env_steps):
            self.agent.epsilon = self.epsilon(ctx.env_step)
            obs = ctx.obs
            action = self.agent.act(obs, deterministic=False)
            next_obs, reward, terminated, truncated, _ = ctx.step(action)
            self.buffer.add(obs, action, reward, next_obs, terminated)
            if terminated or truncated:
                ctx.reset_episode()

            step = ctx.env_step
            if step >= cfg.learning_starts and step % cfg.train_freq == 0 and len(self.buffer) >= cfg.batch_size:
                for _ in range(cfg.gradient_steps):
                    with ctx.timers.update():
                        stats = self.gradient_step(self.buffer.sample(cfg.batch_size, self.rng))
                    # one optimizer step on one batch: n_updates = 1, n_samples = batch_size (same units as PPO)
                    ctx.log_update(n_samples=cfg.batch_size, **stats, epsilon=self.agent.epsilon,
                                   buffer_size=len(self.buffer))
            if step % cfg.target_update_interval == 0:
                with ctx.timers.update():
                    soft_update(self.target_net, self.q_net, cfg.tau)

    def _to_tensors(self, batch: Batch) -> tuple[torch.Tensor, ...]:
        d = self.device
        return (
            torch.from_numpy(batch.obs).to(d),
            torch.from_numpy(batch.actions).to(d),
            torch.from_numpy(batch.rewards).to(d),
            torch.from_numpy(batch.next_obs).to(d),
            torch.from_numpy(batch.terminated).to(d),
        )

    def compute_loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, float]]:
        """Huber loss between ``Q_online(s, a)`` and the Double DQN target, plus the logged statistics."""
        obs, actions, rewards, next_obs, terminated = self._to_tensors(batch)
        q_all = self.q_net(obs)
        q_taken = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = double_dqn_targets(self.q_net, self.target_net, rewards, next_obs, terminated, self.cfg.gamma)
        loss = F.smooth_l1_loss(q_taken, targets)
        with torch.no_grad():
            td = q_taken - targets
            stats = {
                "loss": float(loss),
                "td_loss": float((td * td).mean()),  # mean squared TD error (unclipped), for diagnosis
                "q_mean": float(q_taken.mean()),
                "q_max": float(q_all.max()),
                "target_q_mean": float(targets.mean()),
            }
        return loss, stats

    def gradient_step(self, batch: Batch) -> dict[str, float]:
        """One Adam step on one mini-batch; returns the metrics for ``ctx.log_update`` (grad_norm before clipping)."""
        loss, stats = self.compute_loss(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.n_updates += 1
        return {**stats, "grad_norm": float(grad_norm), "lr": self.optimizer.param_groups[0]["lr"]}

    # -- resume ---------------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "q_net": copy.deepcopy(self.q_net.state_dict()),
            "target_net": copy.deepcopy(self.target_net.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "buffer": self.buffer.state_dict(),
            "rng": copy.deepcopy(self.rng.bit_generator.state),
            "n_updates": self.n_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.buffer.load_state_dict(state["buffer"])
        self.rng.bit_generator.state = state["rng"]  # in place: the agent shares this generator object
        self.n_updates = int(state["n_updates"])

    # -- evaluation / bookkeeping -------------------------------------------------------------------------
    def make_eval_agent(self) -> Agent:
        """A detached greedy copy of the online network: no buffer, no optimizer, no shared generator.

        ``copy.deepcopy`` instead of building a new network, so creating the snapshot consumes no torch RNG.
        """
        snapshot = copy.deepcopy(self.agent)
        snapshot.epsilon = 0.0
        snapshot.rng = np.random.default_rng(0)  # unused by greedy acting; never the trainer's generator
        return snapshot

    def n_parameters(self) -> int:
        """Trainable parameters of the Q-network (the target network is a copy, not a second model)."""
        return self.agent.n_parameters()


def main(argv: Optional[Sequence[str]] = None) -> None:
    TrainingRun.from_cli("ddqn", DDQNTrainer, argv).run()


if __name__ == "__main__":
    main()
