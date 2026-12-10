"""Generate all README figures from the saved evaluation results.

Run after ``scripts/evaluate.py``:
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cstr_rl.plotting import plot_closed_loop, plot_learning_curves, plot_metric_bars, plot_open_loop
from cstr_rl.scenarios import benchmark_scenarios

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"


def median_seeds(raw: pd.DataFrame) -> dict[str, str]:
    """For each RL family, the agent seed with the median mean-IAE over all test episodes (no cherry-picking)."""
    out = {}
    for fam in ("PPO", "SAC"):
        sub = raw[raw["family"] == fam]
        if sub.empty:
            continue
        per_seed = sub.groupby("agent_seed")["IAE"].mean().sort_values()
        out[fam] = str(per_seed.index[len(per_seed) // 2])
    return out


def load_trajectories(scenario: str, seeds: dict[str, str]) -> dict[str, pd.DataFrame]:
    d = RES / "trajectories" / scenario
    trajs: dict[str, pd.DataFrame] = {}
    for name in ("NMPC", "PID", "PID+ramp"):
        f = d / f"{name}.csv"
        if f.exists():
            trajs[name] = pd.read_csv(f)
    for fam, s in seeds.items():
        f = d / f"{fam}_seed{s}.csv"
        if f.exists():
            df = pd.read_csv(f)
            df.attrs["agent_seed"] = s
            trajs[fam] = df
    return trajs


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plot_open_loop(FIG / "open_loop_analysis.png")

    raw = pd.read_csv(RES / "tables" / "raw_metrics.csv", dtype={"agent_seed": str})
    summary = pd.read_csv(RES / "tables" / "summary.csv")
    seeds = median_seeds(raw)
    (RES / "tables" / "median_seeds.json").write_text(json.dumps(seeds, indent=2))

    for name, sc in benchmark_scenarios().items():
        trajs = load_trajectories(name, seeds)
        plot_closed_loop(trajs, f"{name}: {sc.description}", FIG / f"closed_loop_{name}.png")

    plot_metric_bars(summary, FIG / "metrics_comparison.png")

    curves: dict[str, list[pd.DataFrame]] = {}
    for f in sorted((RES / "training").glob("*_seed[0-9].csv")):
        curves.setdefault(f.stem.split("_")[0].upper(), []).append(pd.read_csv(f))
    baselines = json.loads((RES / "tables" / "validation_baselines.json").read_text())
    plot_learning_curves(
        curves, {k: v for k, v in baselines.items() if k in ("NMPC", "PID")}, FIG / "learning_curves.png"
    )
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
