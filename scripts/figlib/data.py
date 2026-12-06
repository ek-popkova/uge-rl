"""Read-only access to the results tree for the figures and tables.

Everything goes through ``common.paths`` (file layout) and ``common.aggregate`` (per-model means, mean over seeds with the
95% Student-t interval, learning curves, plateau, cost), keyed by algorithm / reward / variant / seed. Nothing here knows
which algorithms exist: an algorithm is present if its files are, so DDQN results appear in every figure as soon as they
are on disk. Tuning runs never enter the test-based data (``load_eval_episodes`` drops them).
"""

from __future__ import annotations

import math
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from common.actions import ACTION_NAMES
from common.aggregate import (
    GROUP_KEYS,
    across_seeds_table,
    cost_across_seeds,
    cost_per_model,
    learning_curve_table,
    load_cost_inputs,
    per_model_table,
    steps_to_plateau,
    wilson_interval,
)
from common.config import SUPPLEMENTARY_REWARDS, is_supplementary_reward
from common.metrics import add_return_columns, recompute_return, summarize_metrics
from common.paths import (
    ALGORITHMS,
    MAIN_VARIANT,
    RESULTS_DIR,
    baselines_dir,
    load_eval_episodes,
    load_tuning_val_logs,
    load_val_logs,
    run_dir,
)

RATE_COLUMNS = {"crash_rate": "crashed", "completion_rate": "completed", "near_miss_rate": "near_miss"}


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-model / per-policy columns derived from the summaries: action shares ``share_<ACTION>`` = count / length."""
    out = df.copy()
    for name in ACTION_NAMES:
        out[f"share_{name}"] = out[f"act_{name}"] / out["length"]
    return out


def wide(across: pd.DataFrame, keys: Sequence[str] = GROUP_KEYS) -> pd.DataFrame:
    """``across_seeds_table`` (long: one row per metric) as one row per group with the columns ``<m>``, ``<m>_lo``,
    ``<m>_hi`` and ``<m>_n`` (number of seeds with a value)."""
    if across.empty:
        return pd.DataFrame(columns=list(keys))
    parts = []
    indexed = across.set_index([*keys, "metric"])
    for col, suffix in (("mean", ""), ("ci_low", "_lo"), ("ci_high", "_hi"), ("n_seeds", "_n")):
        p = indexed[col].unstack("metric")  # only the groups that exist (no cartesian product of the keys)
        p.columns = [f"{m}{suffix}" for m in p.columns]
        parts.append(p)
    return pd.concat(parts, axis=1).reset_index()


def seed_stats(per_model: pd.DataFrame) -> pd.DataFrame:
    """Mean over training seeds and 95% t-interval (``common.aggregate.across_seeds_table``), one row per group."""
    if per_model.empty:
        return pd.DataFrame(columns=GROUP_KEYS)
    return wide(across_seeds_table(per_model))


def return_column(reward: str) -> str:
    """``val_log.csv`` column of the return under the training reward (a supplementary preset has none: the
    validation env used the training reward, so it is ``episode_return``)."""
    return "episode_return" if is_supplementary_reward(reward) else f"return_{reward}"


class ResultsData:
    """Lazy, cached view of one results tree (``results/`` or a synthetic test tree)."""

    def __init__(self, root: Path = RESULTS_DIR) -> None:
        self.root = Path(root)

    # ---------------------------------------------------------------- test episodes
    @cached_property
    def per_model(self) -> pd.DataFrame:
        """Level 1 of every non-tuning model (main, sensitivity, supplementary), every condition, with the return under
        every preset (also the supplementary ones) and the action shares."""
        eps = load_eval_episodes(self.root, include_supplementary=True)
        if eps.empty:
            return pd.DataFrame(columns=[*GROUP_KEYS, "train_seed"])
        for name in SUPPLEMENTARY_REWARDS:  # every model scored under the supplementary presets too
            eps[f"return_{name}"] = recompute_return(eps, name)
        return add_derived_columns(per_model_table(eps, include_supplementary=True))

    def models(self, role: Optional[str] = None, condition: Optional[str] = None, **where: Any) -> pd.DataFrame:
        """Rows of ``per_model`` filtered by role, condition and exact column values (``train_seed`` may be a list)."""
        df = self.per_model
        if role is not None:
            df = df[df["role"] == role]
        if condition is not None:
            df = df[df["condition"] == condition]
        for col, value in where.items():
            df = df[df[col].isin(value)] if isinstance(value, (list, tuple, set)) else df[df[col] == value]
        return df

    def algorithms(self, role: str = "main") -> list[str]:
        """Algorithms with test results of ``role``, in the order of ``common.paths.ALGORITHMS``."""
        present = set(self.models(role=role)["algorithm"])
        return [a for a in ALGORITHMS if a in present]

    def rewards(self, algo: str, role: str = "main") -> list[str]:
        return sorted(set(self.models(role=role, algorithm=algo)["train_reward"]))

    # ---------------------------------------------------------------- scripted baselines
    @cached_property
    def baselines(self) -> pd.DataFrame:
        """One row per (policy, condition): means over the test episodes; Wilson 95% interval for the rates (the unit is
        the episode, there is no training seed); returns under every preset; action shares."""
        frames = {path.stem: pd.read_csv(path) for path in sorted(baselines_dir(self.root).glob("*.csv"))
                  if path.stem != "summary"}
        return summarize_baselines(frames)

    def baseline(self, policy: str, condition: str) -> Optional[pd.Series]:
        b = self.baselines
        sel = b[(b["policy"] == policy) & (b["condition"] == condition)] if not b.empty else b
        return None if sel.empty else sel.iloc[0]

    @property
    def val_baselines_path(self) -> Path:
        return self.root / "_analysis" / "baselines_val" / "main.csv"

    @cached_property
    def val_baselines(self) -> pd.DataFrame:
        """The scripted baselines on ``VAL_SEEDS`` (the seeds of the validation curves), condition ``main``: one row per
        policy, summarized like ``baselines``. The episodes are not part of ``results/eval`` (read-only); they are
        computed once with ``common.evaluate.evaluate`` (the code of ``validate``) and cached in
        ``results/_analysis/baselines_val/main.csv`` (``compute_val_baselines``)."""
        if not self.val_baselines_path.exists():
            if self.per_model.empty:  # nothing to compare with: do not start the simulator
                return pd.DataFrame(columns=["policy", "condition"])
            compute_val_baselines(self.val_baselines_path)
        return summarize_baselines({"main": pd.read_csv(self.val_baselines_path)})

    def val_baseline(self, policy: str) -> Optional[pd.Series]:
        b = self.val_baselines
        sel = b[b["policy"] == policy] if not b.empty else b
        return None if sel.empty else sel.iloc[0]

    # ---------------------------------------------------------------- training logs
    def val_logs(self, algo: str, reward: str, variant: str = MAIN_VARIANT,
                 seeds: Optional[Iterable[int]] = None) -> dict[int, pd.DataFrame]:
        logs = load_val_logs(algo, reward, self.root, variant)
        return logs if seeds is None else {s: df for s, df in logs.items() if s in set(seeds)}

    def curve(self, algo: str, reward: str, metric: str, variant: str = MAIN_VARIANT) -> pd.DataFrame:
        """Learning curve (mean and 95% t-interval over seeds per validation point); ``metric="return_own"`` is the
        return under the training reward."""
        logs = self.val_logs(algo, reward, variant)
        column = return_column(reward) if metric == "return_own" else metric
        return learning_curve_table(logs, column)

    def plateaus(self, algo: str, reward: str, variant: str = MAIN_VARIANT) -> pd.DataFrame:
        """``steps_to_plateau`` of the return under the training reward, one row per seed."""
        rows = [{"seed": s, **steps_to_plateau(df, "return_own", reward=reward)}
                for s, df in self.val_logs(algo, reward, variant).items()]
        return pd.DataFrame(rows)

    def update_logs(self, algo: str, reward: str, variant: str = MAIN_VARIANT) -> dict[int, pd.DataFrame]:
        base = run_dir(algo, reward, 0, self.root, variant).parent
        logs = {}
        for path in sorted(base.glob("seed*/update_log.csv")):
            logs[int(path.parent.name.removeprefix("seed"))] = pd.read_csv(path)
        return dict(sorted(logs.items()))

    # ---------------------------------------------------------------- cost and tuning
    @cached_property
    def cost_inputs(self) -> dict[tuple, tuple[pd.DataFrame, dict]]:
        return load_cost_inputs(self.root, MAIN_VARIANT)

    @cached_property
    def cost_per_model(self) -> pd.DataFrame:
        return cost_per_model(self.cost_inputs) if self.cost_inputs else pd.DataFrame()

    @cached_property
    def cost_across_seeds(self) -> pd.DataFrame:
        return cost_across_seeds(self.cost_per_model) if not self.cost_per_model.empty else pd.DataFrame()

    def n_parameters(self, algo: str) -> Optional[int]:
        """Trainable parameters recorded in ``run_meta.json`` (``model.n_parameters``); one value per algorithm."""
        values = {int((meta.get("model") or {}).get("n_parameters") or 0)
                  for (a, *_), (_, meta) in self.cost_inputs.items() if a == algo}
        values.discard(0)
        if len(values) > 1:
            raise ValueError(f"{algo}: runs record different parameter counts {sorted(values)}")
        return values.pop() if values else None

    def tuning_logs(self, algo: str) -> dict[str, pd.DataFrame]:
        return load_tuning_val_logs(algo, self.root)


def summarize_baselines(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """``{condition: per-episode frame with a policy column}`` -> one row per (policy, condition): means over the
    episodes (``summarize_metrics``), Wilson 95% interval for the rates, returns under every preset, action shares."""
    rows = []
    for condition, df in frames.items():
        df = add_return_columns(df)
        for name in SUPPLEMENTARY_REWARDS:
            df[f"return_{name}"] = recompute_return(df, name)
        for policy, g in df.groupby("policy", sort=False):
            row = {"policy": policy, "condition": condition, **summarize_metrics(g)}
            for metric, col in RATE_COLUMNS.items():
                if col in g:
                    k = int(g[col].astype(bool).sum())
                    row[f"{metric}_lo"], row[f"{metric}_hi"] = wilson_interval(k, len(g))
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["policy", "condition"])
    return add_derived_columns(pd.DataFrame(rows))


def compute_val_baselines(path: Path) -> Path:
    """Run every scripted baseline on all ``VAL_SEEDS`` (condition ``main``, default reward: the same call as
    ``common.evaluate.validate``) in this process and write the per-episode frame to ``path``. 4 policies x 20 episodes
    of at most 30 steps (about 2,400 env steps, one to three minutes); runs only if the cache is missing."""
    from common.baselines import BASELINE_NAMES, make_baseline
    from common.config import VAL_SEEDS
    from common.evaluate import evaluate

    frames = []
    for policy in BASELINE_NAMES:
        df = evaluate(make_baseline(policy), "main", "default", VAL_SEEDS, workers=1)
        df.insert(0, "policy", policy)
        frames.append(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def nanmean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else math.nan
