"""DDQN trainer: hand-computed targets / losses / schedules on a fake env (fast), the real harness end to end (slow)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from common.seeding import set_global_seeds
from common.train_config import DDQNConfig, TrainBudget
from common.train_logging import UPDATE_ALGO_METRICS, UPDATE_LOG_COLUMNS, Timers, TrainLogger, read_logs
from common.training import SimulatedInterrupt, TrainContext, TrainingRun, resolve_setup
from ddqn.agent import DDQNAgent
from ddqn.buffer import Batch
from ddqn.train import DDQNTrainer, double_dqn_targets, linear_epsilon, soft_update

GAMMA = 0.99


# ---- helpers ------------------------------------------------------------------------------------------------------------
class FakeEnv:
    """Tiny deterministic env: (5, 5) observations, action 0 after step 1 crashes (terminated), else truncation at 4."""

    def __init__(self, ep_len: int = 4) -> None:
        self.ep_len, self.t = ep_len, 0
        self.history: list[tuple[bool, bool]] = []  # (terminated, truncated) of every step

    def _obs(self, a: int) -> np.ndarray:
        return np.full((5, 5), self.t * 0.1 + a * 0.01, dtype=np.float32)

    def reset(self, seed=None):
        self.t = 0
        return self._obs(0), {}

    def step(self, action):
        a = int(action)
        self.t += 1
        terminated = a == 0 and self.t >= 2
        truncated = not terminated and self.t >= self.ep_len
        self.history.append((terminated, truncated))
        return self._obs(a), 0.1 * a - (5.0 if terminated else 0.0), terminated, truncated, {}


def make_trainer(tmp_path, env=None, **overrides) -> DDQNTrainer:
    params = dict(learning_starts=8, batch_size=4, buffer_size=64, train_freq=2, gradient_steps=2,
                  target_update_interval=10, eps_decay_fraction=0.5)
    params.update(overrides)
    cfg = DDQNConfig(**params)
    budget = TrainBudget(total_env_steps=100, val_every_env_steps=50, val_n_episodes=2, checkpoint_every_env_steps=50)
    set_global_seeds(0)  # as the harness does before building the trainer
    timers = Timers()
    logger = TrainLogger(tmp_path, "ddqn", timers, update_log_every=1)
    ctx = TrainContext("ddqn", cfg, budget, 0, "balanced", env or FakeEnv(), False, 1, logger, timers)
    trainer = DDQNTrainer(ctx)
    ctx.reset_envs()
    return trainer


def rig_constant_q(net: nn.Sequential, values) -> None:
    """Make ``net`` output ``values`` for every observation (output layer: zero weights, bias = values)."""
    with torch.no_grad():
        net[-1].weight.zero_()
        net[-1].bias.copy_(torch.tensor(values, dtype=torch.float32))


def same_params(a: nn.Module, b: nn.Module) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


# ---- pure functions -------------------------------------------------------------------------------------------------------
def test_linear_epsilon_hand_values():
    assert linear_epsilon(0, 1.0, 0.05, 100) == 1.0
    assert linear_epsilon(50, 1.0, 0.05, 100) == pytest.approx(0.525)
    assert linear_epsilon(100, 1.0, 0.05, 100) == 0.05
    assert linear_epsilon(10_000, 1.0, 0.05, 100) == 0.05
    # the decay length follows the budget: 0.3 x 300,000 = 90,000 env steps
    assert DDQNConfig(eps_decay_fraction=0.3).eps_decay_steps(300_000) == 90_000


def test_double_dqn_target_hand_computed_and_differs_from_vanilla():
    online, target = DDQNAgent().q_net, DDQNAgent().q_net
    rig_constant_q(online, [0.0, 1.0, 0.0, 0.0, 0.0])  # online picks action 1 in s'
    rig_constant_q(target, [0.0, 0.5, 2.0, 0.0, 0.0])  # target values: Q_t(s', 1) = 0.5, max = 2.0
    rewards = torch.tensor([1.0, 1.0])
    terminated = torch.tensor([0.0, 1.0])  # row 0: not terminal (e.g. truncated) -> bootstrap; row 1: crash
    next_obs = torch.zeros(2, 25)
    y = double_dqn_targets(online, target, rewards, next_obs, terminated, GAMMA)
    torch.testing.assert_close(y, torch.tensor([1.0 + GAMMA * 0.5, 1.0]))
    vanilla = rewards + GAMMA * (1 - terminated) * target(next_obs).max(dim=1).values  # DQN: max of the target net
    assert vanilla[0].item() == pytest.approx(1.0 + GAMMA * 2.0) and vanilla[0] != y[0]


def test_soft_update_hard_copy_and_polyak():
    src, dst = nn.Linear(2, 1), nn.Linear(2, 1)
    with torch.no_grad():
        src.weight.fill_(2.0), src.bias.fill_(2.0), dst.weight.fill_(0.0), dst.bias.fill_(0.0)
    soft_update(dst, src, 0.5)
    assert torch.all(dst.weight == 1.0) and torch.all(dst.bias == 1.0)
    soft_update(dst, src, 1.0)
    assert same_params(dst, src)


# ---- trainer on the fake env ----------------------------------------------------------------------------------------------
def test_compute_loss_hand_computed(tmp_path):
    trainer = make_trainer(tmp_path)
    rig_constant_q(trainer.q_net, [0.0, 1.0, 0.0, 0.0, 0.0])
    rig_constant_q(trainer.target_net, [0.0, 0.5, 2.0, 0.0, 0.0])
    batch = Batch(
        obs=np.zeros((2, 25), np.float32), actions=np.array([1, 0]), rewards=np.array([1.0, 1.0], np.float32),
        next_obs=np.zeros((2, 25), np.float32), terminated=np.array([0.0, 1.0], np.float32),
    )
    loss, stats = trainer.compute_loss(batch)
    # Q(s, a_taken) = [1, 0]; targets = [1 + 0.99 * 0.5, 1]; TD errors = [-0.495, -1]
    td = np.array([-0.495, -1.0])
    huber = np.where(np.abs(td) < 1, 0.5 * td**2, np.abs(td) - 0.5)
    assert loss.item() == pytest.approx(huber.mean(), rel=1e-6)
    assert stats["td_loss"] == pytest.approx((td**2).mean(), rel=1e-6)
    assert stats["q_mean"] == pytest.approx(0.5) and stats["q_max"] == pytest.approx(1.0)
    assert stats["target_q_mean"] == pytest.approx((1.495 + 1.0) / 2, rel=1e-6)


def test_grad_norm_is_reported_before_clipping(tmp_path):
    trainer = make_trainer(tmp_path, max_grad_norm=1e-8)
    batch = Batch(np.ones((4, 25), np.float32), np.array([0, 1, 2, 3]), np.full(4, 10.0, np.float32),
                  np.ones((4, 25), np.float32), np.zeros(4, np.float32))
    stats = trainer.gradient_step(batch)
    assert stats["grad_norm"] > 1e-3  # far above the clip threshold: the unclipped norm is logged
    assert stats["lr"] == trainer.cfg.lr and trainer.n_updates == 1


def test_buffer_stores_terminated_not_truncated(tmp_path):
    env = FakeEnv()
    trainer = make_trainer(tmp_path, env=env, eps_start=1.0, eps_end=1.0)  # uniform random: crashes and time limits
    trainer.collect_and_update(60)
    term = np.array([t for t, _ in env.history])
    trunc = np.array([u for _, u in env.history])
    assert term.any() and trunc.any()
    np.testing.assert_array_equal(trainer.buffer.terminated[:60], term.astype(np.float32))  # truncations stored as 0


def test_update_schedule(tmp_path):
    trainer = make_trainer(tmp_path)  # learning_starts 8, train_freq 2, gradient_steps 2, batch 4
    trainer.collect_and_update(7)
    assert trainer.n_updates == 0
    trainer.collect_and_update(13)  # env steps 8, 10, ..., 20 -> 7 rounds x 2 gradient steps
    assert trainer.n_updates == 14 == trainer.ctx.logger.update_idx
    assert trainer.ctx.logger.sample_idx == 14 * 4  # every update reports its batch size (n_gradient_samples)
    assert trainer.ctx.env_step == 20 and len(trainer.buffer) == 20


def test_target_network_hard_update_schedule(tmp_path):
    trainer = make_trainer(tmp_path)  # tau 1.0, target_update_interval 10
    trainer.collect_and_update(10)  # updates at 8 and 10, then the copy at 10
    assert same_params(trainer.target_net, trainer.q_net)
    trainer.collect_and_update(2)  # update at 12, no copy
    assert not same_params(trainer.target_net, trainer.q_net)
    trainer.collect_and_update(8)  # copy at 20
    assert same_params(trainer.target_net, trainer.q_net)


def test_epsilon_follows_the_schedule(tmp_path):
    trainer = make_trainer(tmp_path)  # eps 1.0 -> 0.05 over 0.5 x 100 = 50 env steps
    assert trainer.eps_decay_steps == 50
    trainer.collect_and_update(26)
    assert trainer.agent.epsilon == pytest.approx(linear_epsilon(25, 1.0, 0.05, 50))  # epsilon used for step 26
    trainer.collect_and_update(40)
    assert trainer.agent.epsilon == pytest.approx(0.05)


def test_eval_agent_is_a_detached_greedy_copy(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.collect_and_update(20)
    agent = trainer.make_eval_agent()
    assert isinstance(agent, DDQNAgent) and agent.epsilon == 0.0 and agent.rng is not trainer.rng
    assert not hasattr(agent, "buffer") and same_params(agent.q_net, trainer.q_net)
    torch_state = torch.get_rng_state()
    trainer.make_eval_agent()
    assert torch.equal(torch_state, torch.get_rng_state())  # creating a snapshot consumes no torch randomness
    trainer.collect_and_update(10)  # training continues; the snapshot must not change with it
    assert not same_params(agent.q_net, trainer.q_net)


def test_n_parameters_is_the_shared_network_size(tmp_path):
    assert make_trainer(tmp_path).n_parameters() == 73_733


def test_state_dict_round_trip_continues_exactly(tmp_path):
    ref = make_trainer(tmp_path / "ref")
    ref.collect_and_update(30)
    # checkpoint: trainer state through torch.save as the harness does, plus env state and the current obs
    path = tmp_path / "state.pt"
    torch.save(ref.state_dict(), path)
    env_copy, obs_copy, step = copy.deepcopy(ref.ctx.env), copy.deepcopy(ref.ctx.obs), ref.ctx.env_step

    resumed = make_trainer(tmp_path / "res")
    resumed.load_state_dict(torch.load(path, weights_only=False))
    # as the harness does on resume: restore the env state (no reset), the current obs and the step counter
    resumed.ctx.env, resumed.ctx.obs, resumed.ctx.env_step = env_copy, obs_copy, step

    ref.collect_and_update(30)
    resumed.collect_and_update(30)
    assert same_params(ref.q_net, resumed.q_net) and same_params(ref.target_net, resumed.target_net)
    np.testing.assert_array_equal(ref.buffer.obs, resumed.buffer.obs)
    assert ref.n_updates == resumed.n_updates and ref.agent.epsilon == resumed.agent.epsilon


# ---- the real harness, end to end (slow) -------------------------------------------------------------------------------
TOTAL = 80
SMALL = ["--set", "learning_starts=10", "--set", "batch_size=8", "--set", "buffer_size=200",
         "--set", "target_update_interval=20", "--total-steps", str(TOTAL), "--val-every", "40",
         "--val-episodes", "2", "--checkpoint-every", "30", "--update-log-every", "2"]
WALL = {"wall_s", "train_wall_s", "update_time_s", "cum_env_time_s", "cum_update_time_s", "cum_val_time_s",
        "cum_checkpoint_time_s"}


def run_ddqn(root, *, workers=1, interrupt=None, resume=False):
    argv = ["--reward", "balanced", "--seed", "0", "--out-dir", str(root), "--workers", str(workers),
            "--benchmark-steps", "0", *SMALL, *(["--resume"] if resume else [])]
    setup = resolve_setup("ddqn", argv)
    TrainingRun(setup, DDQNTrainer, interrupt_at_env_step=interrupt, quiet=True).run()
    return setup.run_dir


def assert_same_logs(a, b):
    la, lb = read_logs(a), read_logs(b)
    for name in ("train", "update", "val"):
        assert len(la[name]) > 0, name
        drop = lambda df: df.drop(columns=[c for c in df if c in WALL])  # noqa: E731
        pd.testing.assert_frame_equal(drop(la[name]), drop(lb[name]), obj=name)


def assert_same_final_agent(a, b):
    obs = np.random.default_rng(0).normal(size=(32, 5, 5)).astype(np.float32)
    qa = DDQNAgent.from_checkpoint(str(a / "final.pt")).q_values(obs)
    qb = DDQNAgent.from_checkpoint(str(b / "final.pt")).q_values(obs)
    np.testing.assert_array_equal(qa, qb)


@pytest.fixture(scope="module")
def ddqn_run(tmp_path_factory):
    return run_ddqn(tmp_path_factory.mktemp("ddqn"))


@pytest.mark.slow
def test_real_run_writes_every_file_and_schema(ddqn_run):
    d = ddqn_run
    for name in ("train_log.csv", "update_log.csv", "val_log.csv", "run_meta.json", "final.pt", "resume.pt",
                 "milestone_10pct.pt", "milestone_25pct.pt", "milestone_50pct.pt"):
        assert (d / name).exists(), name
    logs = read_logs(d)
    upd = logs["update"]
    assert list(upd.columns) == UPDATE_LOG_COLUMNS["ddqn"]
    assert not upd[UPDATE_ALGO_METRICS["ddqn"]].isna().any().any()  # every DDQN metric is reported
    assert upd["env_step"].min() >= 10 and (np.diff(upd["update_idx"]) > 0).all()
    assert (upd["grad_norm_max"] >= upd["grad_norm"]).all() and (upd["epsilon"].diff().dropna() <= 0).all()
    assert list(logs["val"]["env_step"]) == [40, 80]
    meta = json.loads((d / "run_meta.json").read_text())
    assert meta["status"] == "finished" and meta["model"]["n_parameters"] == 73_733
    assert meta["timing"]["n_updates"] == TOTAL - 10 + 1  # train_freq 1, gradient_steps 1, from env step 10 to 80
    assert meta["resolved"] == {"eps_decay_steps": 24}
    for f in ("final.pt", "milestone_50pct.pt"):
        assert DDQNAgent.from_checkpoint(str(d / f)).n_parameters() == 73_733


@pytest.mark.slow
def test_real_run_resume_equals_uninterrupted(ddqn_run, tmp_path):
    with pytest.raises(SimulatedInterrupt):
        run_ddqn(tmp_path, interrupt=50)
    resumed = run_ddqn(tmp_path, resume=True)
    assert_same_logs(resumed, ddqn_run)
    assert_same_final_agent(resumed, ddqn_run)


@pytest.mark.slow
def test_real_run_independent_of_workers(ddqn_run, tmp_path):
    two = run_ddqn(tmp_path, workers=2)  # validation in a pool of 2 worker processes
    assert_same_logs(two, ddqn_run)
    assert_same_final_agent(two, ddqn_run)
