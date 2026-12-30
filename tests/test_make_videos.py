"""Video collection (scripts/make_videos.py): which episodes and checkpoints are recorded, and the file names."""

import pandas as pd

from common.config import TEST_SEEDS
from common.paths import eval_csv
from scripts.make_videos import ALGOS, FINAL, REWARDS, Clip, plan


def _write_csv(path, crashed_seeds):
    path.parent.mkdir(parents=True, exist_ok=True)
    seeds = list(TEST_SEEDS)
    crashed = [s in crashed_seeds for s in seeds]
    pd.DataFrame({"seed": seeds, "crashed": crashed, "completed": [not c for c in crashed], "near_miss": False,
                  "episode_return": [float(s - seeds[0]) for s in seeds], "length": 30, "overtakes": 0,
                  "lane_changes": 0}).to_csv(path, index=False)


def test_plan_follows_the_video_rule_and_the_fallback(tmp_path):
    s0 = list(TEST_SEEDS)[0]
    for reward in REWARDS:  # DDQN crashes on the 1st and 3rd seed, PPO never: no both_crashed, no ppo_crashed_only
        _write_csv(eval_csv("ddqn", reward, 0, "main", tmp_path), {s0, s0 + 2})
        _write_csv(eval_csv("ppo", reward, 0, "main", tmp_path), set())
    _write_csv(eval_csv("ppo", "speed", 0, "main", tmp_path, "supp-speed"), set())
    folders = {f.path: f for f in plan(tmp_path)}
    main = {p for p in folders if p.startswith("1_reward_default/")}
    assert main == {f"1_reward_default/{n}" for n in (
        f"both_completed_seed{s0 + 1}", f"ddqn_crashed_only_seed{s0}", f"DDQN_crashed_seed{s0}")}
    full = folders[f"1_reward_default/both_completed_seed{s0 + 1}"]
    assert {(c.algo, c.fraction) for c in full.clips} == {(a, f) for a in ALGOS for f in (0.1, 0.25, 0.5, FINAL)}
    assert [c.algo for c in full.pair] == ["ddqn", "ppo"]
    assert [c.fraction for c in folders[f"1_reward_default/DDQN_crashed_seed{s0}"].clips] == [FINAL]


def test_file_names_sort_by_checkpoint():
    names = [Clip("ppo", "safety", "main", f, 10000).file_name("crash") for f in (0.1, 0.25, 0.5, FINAL)]
    assert names == ["PPO_1_10pct_crash.mp4", "PPO_2_25pct_crash.mp4", "PPO_3_50pct_crash.mp4", "PPO_4_final_crash.mp4"]
    assert Clip("ppo", "speed", "supp-speed", FINAL, 1).file_name("completed") == "PPO_speed_4_final_completed.mp4"
