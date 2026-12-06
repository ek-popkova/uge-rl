"""Figures and tables pipeline (``scripts/make_figures.py``, ``scripts/figlib``) on a synthetic results tree.

Fast tier: no environment is created and nothing is rendered by highway-env. The fake tree follows the real schemas
(``EPISODE_COLUMNS``, ``VAL_LOG_COLUMNS``, ``UPDATE_LOG_COLUMNS``, the sensitivity grid and the supplementary registry), with
PPO and DDQN folders. Checks: every figure / table function runs, DDQN is added when present, a missing DDQN does not
crash (and is not mentioned in any figure), an empty tree gives no output, and the hand-built helpers compute what they
claim.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.actions import ACTION_NAMES
from common.aggregate import t_interval
from common.config import REWARDS, TEST_CONDITIONS, TUNING_REWARD
from common.metrics import EPISODE_COLUMNS
from common.paths import eval_csv, run_dir, tuning_variant
from common.train_config import expand_sensitivity_grid, expand_supplementary_runs
from common.train_logging import UPDATE_LOG_COLUMNS, VAL_LOG_COLUMNS
from scripts.figlib.data import ResultsData, seed_stats, wide
from scripts.figlib.figures import FIGURES, clip_interval, valid_range
from scripts.figlib.frames import CROP, Episode, Trace, choose_steps, crop, first_overtake_step, pick_episodes
from scripts.figlib.labels import spread_1d
from scripts.figlib.style import apply_style
from scripts.figlib.tables import TABLES, cell, num, table_conditions, wrap

MAIN_SEEDS = [0, 1, 2, 3, 4]
N_EPISODES = 8
N_VAL = 10


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic tree
# ---------------------------------------------------------------------------------------------------------------------
def _episodes(rng: np.random.Generator, n: int, speed: float, crash_p: float, seed0: int = 10000) -> pd.DataFrame:
    rows = []
    for i in range(n):
        crashed = bool(rng.random() < crash_p)
        length = int(rng.integers(5, 30)) if crashed else 30
        acts = rng.multinomial(length, [0.2] * len(ACTION_NAMES))
        lanes = rng.multinomial(length, [0.2, 0.3, 0.5])
        v = float(speed + rng.normal(0, 0.5))
        row = {name: 0.0 for name in EPISODE_COLUMNS}
        row.update({
            "seed": seed0 + i, "episode_return": float(rng.normal(5, 1)), "return_env": float(rng.normal(20, 1)),
            "sum_high_speed": length * (v - 20) / 10, "sum_right_lane": float(lanes[2]), "lane_changes": int(rng.integers(0, 4)),
            "crashed": crashed, "truncated": not crashed, "completed": not crashed, "length": length, "mean_speed": v,
            "speed_std": 0.5, "distance_m": v * length, "crashes_per_km": (1000 / (v * length)) if crashed else 0.0,
            "min_gap": 20.0, "min_ttc": 5.0, "near_miss": False, "near_miss_steps": 0,
            "rightmost_lane_share": lanes[2] / length, "lane_change_reversals": 0, "n_speed_changes": 2,
            "overtakes": int(rng.integers(0, 5)),
        })
        row.update({f"act_{a}": int(c) for a, c in zip(ACTION_NAMES, acts)})
        row.update({f"lane{k}_steps": int(c) for k, c in enumerate(lanes)})
        rows.append(row)
    return pd.DataFrame(rows)


def _val_log(rng: np.random.Generator, reward: str) -> pd.DataFrame:
    data = {c: np.zeros(N_VAL) for c in VAL_LOG_COLUMNS}
    data["val_idx"] = np.arange(N_VAL)
    data["env_step"] = 12_000 * (np.arange(N_VAL) + 1)
    data["train_wall_s"] = data["wall_s"] = data["env_step"] / 10.0
    trend = np.linspace(0, 1, N_VAL)
    data["mean_speed"] = 20 + 6 * trend + rng.normal(0, 0.2, N_VAL)
    data["crash_rate"] = np.clip(0.5 - 0.45 * trend + rng.normal(0, 0.02, N_VAL), 0, 1)
    data["lane_changes"] = 1 + trend
    for col in [c for c in VAL_LOG_COLUMNS if c.startswith("return_")] + ["episode_return"]:
        data[col] = 1 + 4 * (1 - np.exp(-5 * trend)) + rng.normal(0, 0.05, N_VAL)
    return pd.DataFrame(data)


def _update_log(rng: np.random.Generator, algo: str) -> pd.DataFrame:
    every = 2_000 if algo == "ppo" else 1_000
    steps = np.arange(every, N_VAL * 12_000 + 1, every)
    data = {c: rng.random(len(steps)) for c in UPDATE_LOG_COLUMNS[algo]}
    data["env_step"] = steps
    data["update_idx"] = np.arange(len(steps)) * 10
    if algo == "ppo":
        data["kl_beta"] = np.full(len(steps), np.nan)
    return pd.DataFrame(data)


def _meta(algo: str, reward: str, variant: str, seed: int, overridden=()) -> dict:
    return {"status": "finished",
            "identity": {"algorithm": algo, "train_reward": reward, "seed": seed, "variant": variant,
                         "overridden_keys": list(overridden)},
            "hyperparameters": {k: 0.5 for k in overridden},
            "timing": {"final_env_step": N_VAL * 12_000, "n_updates": 1_000, "n_gradient_samples": 64_000,
                       "train_steps_per_s": 10.0, "update_time_s": 5.0},
            "model": {"n_parameters": 146_438 if algo == "ppo" else 73_733},
            "reproducibility": {"hostname": f"{algo}-machine"}, "inference": {"median_ms": 0.1}}


def _write_run(root: Path, rng, algo: str, reward: str, variant: str, seed: int, conditions, speed: float,
               overridden=()) -> None:
    rd = run_dir(algo, reward, seed, root, variant)
    rd.mkdir(parents=True, exist_ok=True)
    _val_log(rng, reward).to_csv(rd / "val_log.csv", index=False)
    _update_log(rng, algo).to_csv(rd / "update_log.csv", index=False)
    (rd / "run_meta.json").write_text(json.dumps(_meta(algo, reward, variant, seed, overridden)), encoding="utf-8")
    for cond in conditions:
        path = eval_csv(algo, reward, seed, cond, root, variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        _episodes(rng, N_EPISODES, speed, 0.1).to_csv(path, index=False)


def build_tree(root: Path, algos=("ppo", "ddqn")) -> Path:
    rng = np.random.default_rng(0)
    speeds = {"ppo": 22.0, "ddqn": 28.0}
    for algo in algos:
        for reward in REWARDS:
            for seed in MAIN_SEEDS:
                _write_run(root, rng, algo, reward, "main", seed, TEST_CONDITIONS, speeds[algo])
        for run in expand_sensitivity_grid():
            if run.algo == algo:
                _write_run(root, rng, algo, "balanced", run.variant, run.seed, ["main"], speeds[algo], run.overrides)
        for run in expand_supplementary_runs():
            if run.algo == algo:
                _write_run(root, rng, algo, run.reward, run.variant, run.seed, ["main"], speeds[algo] + 2, run.overrides)
        for name, keys in (("default", ()), ("lrhigh", ("lr",))):
            rd = run_dir(algo, TUNING_REWARD, 99, root, tuning_variant(name))
            rd.mkdir(parents=True, exist_ok=True)
            _val_log(rng, TUNING_REWARD).to_csv(rd / "val_log.csv", index=False)
            (rd / "run_meta.json").write_text(json.dumps(_meta(algo, TUNING_REWARD, tuning_variant(name), 99, keys)))
    val = root / "_analysis" / "baselines_val" / "main.csv"  # cache of the baselines on VAL_SEEDS (F2)
    val.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([_episodes(rng, N_EPISODES, sp, cr).assign(policy=p) for p, sp, cr in
               (("random", 24.2, 0.7), ("idle", 24.8, 0.6), ("slower", 20.0, 0.0), ("faster", 28.9, 1.0))]).to_csv(
        val, index=False)
    base = root / "eval" / "baselines"
    base.mkdir(parents=True, exist_ok=True)
    for cond in TEST_CONDITIONS:
        frames = []
        for policy, speed, crash in (("random", 24.9, 0.8), ("idle", 24.7, 0.7), ("slower", 20.0, 0.0), ("faster", 28.8, 1.0)):
            frames.append(_episodes(rng, N_EPISODES, speed, crash).assign(policy=policy))
        pd.concat(frames).to_csv(base / f"{cond}.csv", index=False)
    return root


@pytest.fixture(scope="module")
def both_tree(tmp_path_factory) -> Path:
    apply_style()
    return build_tree(tmp_path_factory.mktemp("both") / "results")


@pytest.fixture(scope="module")
def ppo_tree(tmp_path_factory) -> Path:
    apply_style()
    return build_tree(tmp_path_factory.mktemp("ppo") / "results", algos=("ppo",))


@pytest.fixture(scope="module")
def both_data(both_tree) -> ResultsData:
    return ResultsData(both_tree)  # cached properties: the tree is read once per module


@pytest.fixture(scope="module")
def ppo_data(ppo_tree) -> ResultsData:
    return ResultsData(ppo_tree)


def _texts(fig) -> str:
    texts = [t.get_text() for t in fig.findobj(lambda o: hasattr(o, "get_text"))]
    return " ".join(texts)


# ---------------------------------------------------------------------------------------------------------------------
# Figures and tables on the synthetic tree
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", list(FIGURES))
def test_every_figure_runs_and_adds_ddqn(both_data, key):
    import matplotlib.pyplot as plt

    assert both_data.algorithms("main") == ["ddqn", "ppo"]
    figs = FIGURES[key](both_data)
    assert figs, f"{key} produced nothing"
    for f in figs:
        assert f.caption and f.name
    if key in ("F1", "F2", "F4"):  # figures whose key names the algorithms when there are several
        assert "Double DQN" in _texts(figs[0].fig) and "PPO" in _texts(figs[0].fig)
    if key == "F5":  # return (results) and speed (appendix), one panel per (algorithm, parameter): 4 with both
        assert [f.name for f in figs] == ["f5_sensitivity", "f5b_sensitivity_speed"]
        assert all(len(f.fig.axes) == 4 for f in figs)
    if key == "F7":
        assert {f.name for f in figs} == {"f7_diagnostics_ddqn", "f7_diagnostics_ppo"}
    for f in figs:
        plt.close(f.fig)


@pytest.mark.parametrize("key", list(FIGURES))
def test_every_figure_runs_without_ddqn(ppo_data, key):
    import matplotlib.pyplot as plt

    figs = FIGURES[key](ppo_data)
    assert figs, f"{key} produced nothing"
    for f in figs:
        assert "Double DQN" not in _texts(f.fig) and "DDQN" not in _texts(f.fig)
        plt.close(f.fig)


def test_empty_tree_gives_no_output(tmp_path):
    data = ResultsData(tmp_path / "results")
    for key, fn in FIGURES.items():
        assert fn(data) == [], key
    for key, fn in TABLES.items():
        if key != "T5":  # T5 comes from the frozen configs, not from results
            assert fn(data) == [], key
    assert table_conditions(data) == []


@pytest.mark.parametrize("key", list(TABLES))
def test_tables_cover_present_algorithms(both_data, ppo_data, key):
    both = "".join(t.tex for t in TABLES[key](both_data))
    only = "".join(t.tex for t in TABLES[key](ppo_data))
    assert both and only
    if key in ("T1", "T2", "T3"):
        assert "\\ddqn{}" in both and "\\ppo{}" in both
        assert "\\ddqn{}" not in only
    if key == "T4":
        assert len(TABLES[key](both_data)) == 2 and len(TABLES[key](ppo_data)) == 1
    for tex in (both, only):
        assert tex.count("\\begin{tabular}") == tex.count("\\end{tabular}") and "nan" not in tex.lower()


def test_cli_end_to_end_and_partial_rerun_keeps_captions(both_tree, tmp_path):
    from scripts.make_figures import main

    dirs = ["--figure-dir", str(tmp_path / "fig"), "--preview-dir", str(tmp_path / "prev"),
            "--generated-dir", str(tmp_path / "gen")]
    first = ["--only", "F1,F4,T1,T3", "--format", "png"]
    assert main(["--root", str(both_tree), "--skip-checks", *first, *dirs]) == 0
    assert (tmp_path / "prev" / "f1_tradeoff.png").exists() and not (tmp_path / "fig").exists()
    assert (tmp_path / "gen" / "tab_main_results.tex").exists() and (tmp_path / "gen" / "tab_conditions.tex").exists()
    captions = (tmp_path / "gen" / "captions.md").read_text(encoding="utf-8")
    assert "## f1_tradeoff" in captions and "## tab_cost" in captions and "## f2_learning_curves" not in captions
    assert main(["--root", str(both_tree), "--skip-checks", "--only", "T2", "--format", "pdf", *dirs]) == 0
    again = (tmp_path / "gen" / "captions.md").read_text(encoding="utf-8")
    assert "## tab_cost" in again and "## f1_tradeoff" in again and "## tab_reward_design" in again  # merged
    assert "## f4_density" in (tmp_path / "prev" / "INDEX.md").read_text(encoding="utf-8")
    assert (tmp_path / "prev" / "INDEX.md").exists()


# ---------------------------------------------------------------------------------------------------------------------
# Hand-built cases of the helpers
# ---------------------------------------------------------------------------------------------------------------------
def test_seed_stats_is_mean_and_t_interval_over_seeds():
    per_model = pd.DataFrame({
        "algorithm": "ppo", "train_reward": "balanced", "variant": "main", "role": "main", "condition": "main",
        "train_seed": [0, 1, 2], "n_episodes": 100, "mean_speed": [20.0, 21.0, 23.0],
        "share_IDLE": [0.2, 0.4, 0.6],
    })
    s = seed_stats(per_model).iloc[0]
    lo, hi = t_interval(np.array([20.0, 21.0, 23.0]))
    assert s["mean_speed"] == pytest.approx(64 / 3)
    assert (s["mean_speed_lo"], s["mean_speed_hi"]) == pytest.approx((lo, hi))
    assert s["share_IDLE"] == pytest.approx(0.4) and s["mean_speed_n"] == 3


def test_wide_keeps_only_existing_groups():
    """Regression: pivoting with dropna=False built the cartesian product of the keys (empty rows in F3)."""
    across = pd.DataFrame([
        {"algorithm": "ppo", "train_reward": "balanced", "variant": "main", "role": "main", "condition": "main",
         "metric": "x", "mean": 1.0, "ci_low": 0.5, "ci_high": 1.5, "n_seeds": 3},
        {"algorithm": "ppo", "train_reward": "speed", "variant": "supp-speed", "role": "supplementary",
         "condition": "main", "metric": "x", "mean": 2.0, "ci_low": 1.5, "ci_high": 2.5, "n_seeds": 5},
    ])
    w = wide(across)
    assert len(w) == 2 and list(w["x"]) == [1.0, 2.0] and list(w["x_n"]) == [3, 5]


def test_action_shares_are_counts_over_length(ppo_data):
    pm = ppo_data.per_model
    total = sum(pm[f"share_{a}"] for a in ACTION_NAMES)
    assert np.allclose(total, 1.0)


def test_supplementary_presets_get_a_return_column(ppo_data):
    pm = ppo_data.per_model
    assert "return_speed" in pm and pm["return_speed"].notna().all()


def test_pick_episodes_contrast_and_failure():
    def frame(rows):
        return pd.DataFrame(rows, columns=["seed", "crashed", "overtakes", "lane_changes", "length"])

    a = frame([(1, False, 0, 1, 30), (2, False, 1, 1, 30), (3, False, 0, 0, 30), (4, False, 0, 0, 30), (5, True, 0, 0, 12)])
    b = frame([(1, False, 6, 3, 30), (2, False, 2, 4, 30), (3, False, 6, 5, 30), (4, True, 3, 2, 17), (5, False, 9, 9, 30)])
    eps = pick_episodes(a, b, n_contrast=2)
    # contrast: largest overtake difference (seeds 1 and 3: +6), ties by lane-change difference (3: +5 before 1: +2)
    assert [(e.seed, e.kind) for e in eps] == [(3, "contrast"), (1, "contrast"), (4, "failure")]
    assert eps[-1].lengths == (30, 17) and eps[-1].crashed == (False, True)  # b crashed, a did not: preferred


def test_pick_episodes_failure_falls_back_to_any_crash():
    cols = ["seed", "crashed", "overtakes", "lane_changes", "length"]
    a = pd.DataFrame([(1, True, 0, 0, 10), (2, False, 0, 0, 30)], columns=cols)
    b = pd.DataFrame([(1, False, 1, 0, 30), (2, False, 1, 0, 30)], columns=cols)
    eps = pick_episodes(a, b, n_contrast=1)
    assert [(e.seed, e.kind) for e in eps] == [(2, "contrast"), (1, "failure")]


def test_first_overtake_step_is_the_first_vehicle_that_leaves_the_set_ahead():
    assert first_overtake_step([{1, 2}, {1, 2}, {1, 2, 3}, {2, 3}, {3}]) == 3  # vehicle 1 passed between steps 2 and 3
    assert first_overtake_step([{1}, {1}, {1, 2}]) is None  # only new vehicles ahead: no overtake
    assert first_overtake_step([]) is None


def test_choose_steps_around_overtake_and_up_to_the_crash():
    def trace(length, overtake=None, crashed=False):
        return Trace(tuple([25.0] * (length + 1)), tuple([2] * (length + 1)), crashed, overtake)

    contrast = Episode(1, "contrast", (30, 30), (False, False))
    assert choose_steps(contrast, [trace(30), trace(30, overtake=9)]) == [7, 9, 11]  # second model's first overtake
    assert choose_steps(contrast, [trace(30), trace(30, overtake=1)]) == [0, 2, 4]  # clipped at the start
    assert choose_steps(contrast, [trace(30), trace(30, overtake=30)]) == [26, 28, 30]  # clipped at the end
    assert choose_steps(contrast, [trace(30), trace(30)]) == [10, 20, 30]  # no overtake: evenly spread
    failure = Episode(2, "failure", (30, 18), (False, True))
    assert choose_steps(failure, [trace(30), trace(18, crashed=True)]) == [14, 16, 18]  # ends at the crash


def test_crop_keeps_the_ego_position_of_the_renderer():
    frame = np.zeros((150, 600, 3), dtype=np.uint8)
    frame[75, 180] = 255  # ego centre: centering_position (0.3, 0.5) of the 600 x 150 screen
    out = crop(frame)
    assert out.shape[:2] == (round(CROP[3] * 150) - round(CROP[2] * 150), round(CROP[1] * 600) - round(CROP[0] * 600))
    assert out.sum() == 255 * 3  # the ego pixel is inside the crop


def test_figure_intervals_are_clipped_to_the_valid_range():
    assert valid_range("crash_rate") == (0.0, 1.0) and valid_range("share_IDLE") == (0.0, 1.0)
    assert valid_range("lane_changes") == (0.0, math.inf) and valid_range("return_balanced") == (-math.inf, math.inf)
    lo, hi = clip_interval("crash_rate", np.array([-0.02, 0.1]), np.array([0.5, 1.2]))
    assert list(lo) == [0.0, 0.1] and list(hi) == [0.5, 1.0]
    assert clip_interval("return_balanced", -5.0, 5.0) == (-5.0, 5.0)


@pytest.mark.parametrize("key", list(FIGURES))
def test_figure_text_has_no_tex_dashes_or_glyphs_missing_in_computer_modern(both_data, key):
    """Figure text is not LaTeX: "--" must be an en dash, and cmr10 draws "_", "<", ">", "|" as other glyphs."""
    import re
    import matplotlib.pyplot as plt

    for f in FIGURES[key](both_data):
        for text in [t.get_text() for t in f.fig.findobj(lambda o: hasattr(o, "get_text"))]:
            plain = re.sub(r"\$[^$]*\$", "", text)  # mathtext is drawn with the math font, which has these glyphs
            assert "--" not in plain and not set(plain) & set("_<>|"), (f.name, text)
        plt.close(f.fig)


def test_spread_1d_keeps_order_and_minimum_gap():
    out = spread_1d([1.0, 1.05, 3.0, 1.02], 0.2)
    order = np.argsort([1.0, 1.05, 3.0, 1.02])
    assert np.all(np.diff(out[order]) >= 0.2 - 1e-9)
    assert out[2] == pytest.approx(3.0)  # far label untouched


def test_cell_and_num_formatting():
    assert num(float("nan")) == "--" and num(None) == "--"
    assert num(-0.5) == "$-0.50$" and num(12345.6, 0) == "$12{,}346$"
    # top-aligned: the row label lines up with the mean, the interval sits below it
    assert cell(1.234, 1.0, 1.5) == "\\begin{tabular}[t]{@{}c@{}}$1.23$\\\\{\\scriptsize $[1.00, 1.50]$}\\end{tabular}"
    assert cell(0.5, -0.001, 1234.5, 2).endswith("{\\scriptsize $[0.00, 1{,}234.50]$}\\end{tabular}")  # no "-0.00"
    assert num(-0.004) == "$0.00$"
    assert cell(2.0) == "$2.00$"  # no interval with fewer than two seeds
    assert "3/5 reached" in cell(float("nan"), note="3/5 reached")


def test_wrap_rejects_a_wrong_column_count():
    with pytest.raises(ValueError, match="cells"):
        wrap("@{}ll@{}", ["a & b \\\\"], ["1 & 2 & 3 \\\\"])
    tex = wrap("@{}ll@{}", ["a & b \\\\"], ["1 & 2 \\\\", "\\addlinespace"])
    assert "\\addlinespace" not in tex and math.isfinite(len(tex))
