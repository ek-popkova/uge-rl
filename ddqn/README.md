# Double DQN

Value-based agent. Owner: Achraf Içame (all DDQN runs, tuning and sensitivity are trained on the DDQN machine; see the root README, "Team").

Code: `buffer.py` (uniform circular replay buffer; stores `terminated` only, so a time-limit truncation bootstraps), `agent.py`
(`DDQNAgent`: the shared 25-256-256-5 Q-network, greedy / epsilon-greedy `act`, self-describing checkpoints), `train.py`
(`DDQNTrainer` on the shared harness: Double DQN target, Huber loss, Adam, gradient clipping, linear epsilon over
`eps_decay_fraction x total_env_steps`, hard or Polyak target updates). Report: section 3.2.

Hyperparameters: decided by tuning (`tune-target2000`, `docs/tuning_log.md`), plain defaults of `DDQNConfig` in
`common/train_config.py`: lr 5e-4, buffer 50,000, batch 64, learning starts 1,000, 1 gradient step per env step, target copy every
2,000 env steps, epsilon 1.0 -> 0.05 over 30% of the budget, gradient-norm clip 10.

```bash
python -m ddqn.train --reward balanced --seed 0 --force                     # one main-grid run (seeds 0-4, four rewards)
python -m ddqn.train --reward balanced --seed 0 --force --resume            # continue after an interruption
python -m pytest tests/test_ddqn_buffer.py tests/test_ddqn_agent.py tests/test_ddqn_trainer.py
```
