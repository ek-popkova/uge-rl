"""Figures and tables of the report from the results tree (read-only), for every algorithm whose results exist.

    python -m scripts.make_figures                       # everything (F1-F8, T1-T6)
    python -m scripts.make_figures --only F1,F3,T1       # a subset
    python -m scripts.make_figures --format pdf          # vector files only
    python -m scripts.make_figures --no-video            # everything except F8 (F8 renders videos, slow)

Outputs:
    report/figures/<name>.pdf                    vector figures for \\includegraphics (committed)
    results/_analysis/figures_preview/<name>.png previews + INDEX.md (git-ignored)
    report/generated/<name>.tex                  booktabs tabular snippets for \\input (committed)
    report/generated/captions.md                 a draft caption for every figure and table
    report/generated/videos.tex                  the recorded F8 videos, for the appendix
    results/videos/<model>/*.mp4                 F8 videos (git-ignored, recorded by scripts/record_video.py)

Every number comes from ``common.paths`` / ``common.aggregate`` keyed by algorithm / reward / variant / seed: when DDQN
results appear, re-running the same command adds them (same colours, axes and tables) without code changes. Missing
algorithms are noted in the log ("PPO only"), never in a figure. Test results (``results/eval``) feed the final-performance
figures and tables, validation / update logs the curves and the cost; tuning runs never enter a test-based figure.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path
from typing import Optional, Sequence

from common.aggregate import check_sensitivity_runs, check_supplementary_runs
from common.paths import ALGORITHMS, RESULTS_DIR, ROLES
from scripts.figlib.data import ResultsData
from scripts.figlib.figures import FIGURES
from scripts.figlib.style import FIGURE_DIR, GENERATED_DIR, PREVIEW_DIR, algo_label, apply_style, log, save
from scripts.figlib.tables import TABLES, table_conditions

FIGURE_KEYS = [*FIGURES, "F8"]
TABLE_KEYS = list(TABLES)
EXTRA_TABLES = {"F4": [table_conditions]}  # the long / precise table belongs to the density figure

# Suggested LaTeX labels (the chapters set them; listed in captions.md).
LABELS = {
    "f1_tradeoff": "fig:tradeoff", "f2_learning_curves": "fig:learning-curves", "f3_actions": "fig:actions",
    "f4_density": "fig:density", "f5_sensitivity": "fig:sensitivity",
    "f5b_sensitivity_speed": "fig:sensitivity-speed","f6_supplementary": "fig:supplementary",
    "f7_diagnostics_ppo": "fig:diagnostics-ppo", "f7_diagnostics_ddqn": "fig:diagnostics-ddqn", "f8_frames": "fig:frames",
    "f8b_frames_ddqn": "fig:frames-ddqn",
    "tab_main_results": "tab:main-results", "tab_reward_design": "tab:reward-design", "tab_conditions": "tab:conditions",
    "tab_cost": "tab:cost", "tab_tuning_ppo": "tab:tuning-ppo", "tab_tuning_ddqn": "tab:tuning-ddqn",
    "tab_hyperparameters": "tab:hyperparameters", "tab_supplementary": "tab:supplementary",
}
# One line per figure for the preview index: what is plotted (the caption says how).
SHOWS = {
    "f1_tradeoff": "where every trained model and baseline sits between speed and safety (main figure)",
    "f2_learning_curves": "how return, speed, crash rate and lane changes evolve during training",
    "f3_actions": "which meta-actions each reward preset (and each baseline) ends up using",
    "f4_density": "how speed and crash rate change on unseen traffic densities",
    "f5_sensitivity": "whether the learning rate and the clip range move the return outside the base CI",
    "f5b_sensitivity_speed": "the same sensitivity runs, mean speed (appendix)",
    "f6_supplementary": "PPO-KL, A2C, the entropy pilot and the speed reward next to their main-grid references",
    "f7_diagnostics_ppo": "PPO optimisation health: entropy, KL per update, clip fraction, explained variance",
    "f7_diagnostics_ddqn": "Double DQN optimisation health: TD loss, Q-values, epsilon, gradient norm",
    "f8_frames": "the same test episodes driven by two models (following vs overtaking, one failure case)",
    "f8b_frames_ddqn": "the same test episodes driven by PPO and Double DQN under the balanced reward",
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=str, default="", help=f"comma-separated subset of {FIGURE_KEYS + TABLE_KEYS}")
    p.add_argument("--format", type=str, default="pdf,png", help="figure formats: pdf (report/figures), png (preview)")
    p.add_argument("--no-video", action="store_true", help="skip F8 (records videos with scripts/record_video.py)")
    p.add_argument("--skip-checks", action="store_true",
                   help="do not run check_sensitivity_runs / check_supplementary_runs (synthetic trees only)")
    p.add_argument("--root", type=Path, default=RESULTS_DIR, help="results tree (read-only)")
    p.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    p.add_argument("--preview-dir", type=Path, default=PREVIEW_DIR)
    p.add_argument("--generated-dir", type=Path, default=GENERATED_DIR)
    args = p.parse_args(argv)
    keys = [k.strip() for k in args.only.split(",") if k.strip()] or FIGURE_KEYS + TABLE_KEYS
    unknown = [k for k in keys if k not in FIGURE_KEYS + TABLE_KEYS]
    if unknown:
        p.error(f"unknown keys {unknown}; choose from {FIGURE_KEYS + TABLE_KEYS}")
    if args.no_video and "F8" in keys:
        keys.remove("F8")
    args.keys = keys
    args.formats = [f.strip() for f in args.format.split(",") if f.strip()]
    bad = [f for f in args.formats if f not in ("pdf", "png")]
    if bad:
        p.error(f"unknown formats {bad}; choose from pdf, png")
    return args


# ---------------------------------------------------------------------------------------------------------------------
# captions.md and INDEX.md: one section per item, merged so that a --only run keeps the other entries
# ---------------------------------------------------------------------------------------------------------------------
_SECTION = re.compile(r"^## (\S+)\n", re.M)


def _read_sections(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    parts = _SECTION.split(text)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def _order(name: str) -> tuple:
    return (0 if name.startswith("f") else 1, name)


def write_captions(path: Path, entries: dict[str, str]) -> None:
    sections = _read_sections(path)
    sections.update(entries)
    lines = ["# Draft captions (generated by `scripts/make_figures.py`)", "",
             "One section per figure / table: suggested label, how to include it, a factual draft caption. Numbers in "
             "captions come from the data or the frozen config. Edit the caption in the chapter, not here (this file "
             "is regenerated).", ""]
    for name in sorted(sections, key=_order):
        lines += [f"## {name}", "", sections[name], ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# Suggested section (results chapter unless listed): training diagnostics and secondary views go to the appendix.
APPENDIX = {"f5b_sensitivity_speed", "f7_diagnostics_ppo", "f7_diagnostics_ddqn", "tab_hyperparameters",
            "tab_tuning_ppo", "tab_tuning_ddqn"}


def caption_entry(name: str, caption: str, is_table: bool) -> str:
    label = LABELS.get(name, ("tab:" if is_table else "fig:") + name.replace("_", "-"))
    include = (f"`\\input{{generated/{name}}}`" if is_table else f"`\\includegraphics[width=\\textwidth]{{{name}}}`")
    place = "appendix" if name in APPENDIX else "results chapter"
    return f"- label: `{label}`\n- placement: {place}\n- include: {include}\n\n{caption}"


def write_index(path: Path, entries: dict[str, str]) -> None:
    sections = _read_sections(path)
    sections.update(entries)
    lines = ["# Figure previews", "", "Generated by `python -m scripts.make_figures`; PNG previews of "
             "`report/figures/*.pdf`. Captions: `report/generated/captions.md`.", ""]
    if (path.parent / "compiled").is_dir():
        lines += ["Typeset check: `compiled/` holds the pages of a LaTeX test document that inputs every table and "
                  "figure at its final width with the report preamble (`compiled/figtest.pdf`, one PNG per page).", ""]
    for name in sorted(sections, key=_order):
        lines += [f"## {name}", "", sections[name], ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_video_list(path: Path, videos: Sequence[Path], root: Path) -> None:
    rel = [p.relative_to(root.parent).as_posix() if p.is_relative_to(root.parent) else p.as_posix() for p in videos]
    rel = list(dict.fromkeys(rel))  # an episode shown in both frame figures is listed once
    lines = ["% Generated by scripts/make_figures.py (F8): videos of the episodes shown in the frame figure.",
             "{\\small\\begin{itemize}"] + [f"  \\item \\path{{{r}}}" for r in rel] + ["\\end{itemize}}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("matplotlib", "fontTools", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    apply_style()
    start = time.perf_counter()
    data = ResultsData(args.root)
    if not args.skip_checks:
        n_sens, n_supp = len(check_sensitivity_runs(args.root)), len(check_supplementary_runs(args.root))
        log.info("checked %d sensitivity and %d supplementary runs against their main-grid base runs", n_sens, n_supp)
    for role in ROLES[:2] + ROLES[3:]:
        present = data.algorithms(role)
        missing = [a for a in ALGORITHMS if a not in present]
        log.info("test results, role %-13s: %s%s", role, ", ".join(algo_label(a) for a in present) or "none",
                 f" ({' and '.join(algo_label(a) for a in present)} only)" if present and missing else "")

    captions, previews = {}, {}
    for key in args.keys:
        if key in FIGURES or key == "F8":
            if key == "F8":
                from scripts.figlib.frames import ALGO_MODELS, fig_frames

                figs, episodes, videos = fig_frames(root=args.root)
                figs_algo, _, videos_algo = fig_frames(ALGO_MODELS, root=args.root, name="f8b_frames_ddqn")
                figs, videos = figs + figs_algo, videos + videos_algo
                if videos:
                    write_video_list(args.generated_dir / "videos.tex", videos, args.root)
                    log.info("F8 videos (git-ignored):\n  %s", "\n  ".join(map(str, videos)))
            else:
                figs = FIGURES[key](data)
            for f in figs:
                paths = save(f.fig, f.name, args.formats, args.figure_dir, args.preview_dir)
                log.info("%s -> %s", key, ", ".join(str(p) for p in paths))
                captions[f.name] = caption_entry(f.name, f.caption, is_table=False)
                previews[f.name] = (f"![{f.name}]({f.name}.png)\n\n**Shows:** {SHOWS.get(f.name, '')}\n\n"
                                    f"**Draft caption:** {f.caption}")
        tables = list(EXTRA_TABLES.get(key, [])) + ([TABLES[key]] if key in TABLES else [])
        for fn in tables:
            for t in fn(data):
                path = args.generated_dir / f"{t.name}.tex"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(t.tex, encoding="utf-8")
                log.info("%s -> %s", key, path)
                captions[t.name] = caption_entry(t.name, t.caption, is_table=True)
    write_captions(args.generated_dir / "captions.md", captions)
    if "png" in args.formats and previews:
        write_index(args.preview_dir / "INDEX.md", previews)
    log.info("done in %.0f s", time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
