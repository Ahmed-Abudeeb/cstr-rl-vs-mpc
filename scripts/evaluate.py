"""Evaluate every controller on every benchmark scenario and write the result tables.

Outputs:
    results/tables/raw_metrics.csv           one row per (controller, scenario, noise seed)
    results/tables/summary.csv / summary.md  mean ± std per controller family and scenario
    results/tables/validation_baselines.json PID / NMPC return on the RL validation set
    results/trajectories/<scenario>/<controller>.csv   trajectories for noise seed 0

Usage:
    python scripts/evaluate.py [--noise-seeds 5]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TABLES = ROOT / "results" / "tables"
TRAJ = ROOT / "results" / "trajectories"

METRIC_COLS = [
    "IAE",
    "ISE",
    "settling_time",
    "ss_offset",
    "overshoot_pct",
    "violation_time",
    "max_violation",
    "control_TV",
    "compute_ms_mean",
    "compute_ms_max",
    "return",
]


def build_controller(spec: str):
    """Create a controller from a spec string such as 'PID', 'NMPC' or 'SAC/2'."""
    from cstr_rl.controllers import NMPCController, PIDController, PIDGains, RLController

    if spec == "PID":
        return PIDController(PIDGains.load(MODELS / "pid_gains.json"))
    if spec == "PID+ramp":
        c = PIDController(replace(PIDGains.load(MODELS / "pid_gains.json"), sp_ramp=10.0))
        c.name = "PID+ramp"
        return c
    if spec == "NMPC":
        return NMPCController()
    algo, seed = spec.split("/")
    return RLController.load(MODELS / f"{algo.lower()}_seed{seed}.zip", name=spec)


def _evaluate(job: tuple[str, int]) -> list[dict]:
    spec, n_noise = job
    import torch

    torch.set_num_threads(1)
    from cstr_rl.metrics import compute_metrics
    from cstr_rl.scenarios import benchmark_scenarios
    from cstr_rl.simulate import run_episode

    ctrl = build_controller(spec)
    family, _, agent_seed = spec.partition("/")
    rows = []
    for name, sc in benchmark_scenarios().items():
        for s in range(n_noise):
            df = run_episode(ctrl, sc, seed=1000 + s)
            if s == 0:
                out = TRAJ / name
                out.mkdir(parents=True, exist_ok=True)
                df.to_csv(out / f"{spec.replace('/', '_seed')}.csv", index=False, float_format="%.5g")
            m = compute_metrics(df)
            rows.append(
                {"controller": spec, "family": family, "agent_seed": agent_seed, "scenario": name, "noise_seed": s, **m}
            )
    return rows


def _validation_return(spec: str) -> tuple[str, float]:
    """Return of a classical controller on the RL validation scenarios (reference for learning curves)."""
    from cstr_rl.simulate import run_episode
    from cstr_rl.training import validation_scenarios

    ctrl = build_controller(spec)
    rets = [float(np.nansum(run_episode(ctrl, sc, seed=i)["reward"])) for i, sc in enumerate(validation_scenarios())]
    return spec, float(np.mean(rets))


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean and std per (family, scenario), over agent seeds and noise seeds."""
    g = raw.groupby(["scenario", "family"], sort=False)[METRIC_COLS]
    mean, std = g.mean(), g.std()
    out = mean.copy()
    for c in METRIC_COLS:
        out[c + "_std"] = std[c]
    # Fraction of episodes with any constraint violation (a runaway indicator)
    out["violation_rate"] = (
        raw.assign(v=raw["max_violation"] > 0).groupby(["scenario", "family"], sort=False)["v"].mean()
    )
    return out.reset_index()


def to_markdown(summary: pd.DataFrame) -> str:
    """Compact Markdown table (mean ± std)."""
    lines = [
        "| Scenario | Controller | IAE [K·min] | Settling [min] | SS offset [K] | Overshoot [%] | Episodes violating T>375 K | Max excess [K] | TV(Tc) [K] | CPU/step [ms] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def pm(r: pd.Series, c: str, fmt: str = ".1f") -> str:
        if np.isnan(r[c]):
            return "–"
        return f"{r[c]:{fmt}} ± {r[c + '_std']:{fmt}}"

    for _, r in summary.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['family']} | {pm(r, 'IAE')} | {pm(r, 'settling_time', '.2f')} | "
            f"{pm(r, 'ss_offset', '.1f')} | {pm(r, 'overshoot_pct', '.0f')} | {r['violation_rate'] * 100:.0f} % | {r['max_violation']:.1f} | "
            f"{r['control_TV']:.0f} | {r['compute_ms_mean']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--noise-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)

    specs = ["NMPC", "PID", "PID+ramp"]
    for algo in ("PPO", "SAC"):
        specs += [f"{algo}/{p.stem.split('seed')[1]}" for p in sorted(MODELS.glob(f"{algo.lower()}_seed[0-9].zip"))]
    print("Controllers:", specs, flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for chunk in ex.map(_evaluate, [(s, args.noise_seeds) for s in specs]) for r in chunk]
        baselines = dict(ex.map(_validation_return, ["PID", "PID+ramp", "NMPC"]))

    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / "raw_metrics.csv", index=False, float_format="%.5g")
    summary = summarize(raw)
    summary.to_csv(TABLES / "summary.csv", index=False, float_format="%.5g")
    (TABLES / "summary.md").write_text(to_markdown(summary))
    (TABLES / "validation_baselines.json").write_text(json.dumps(baselines, indent=2))
    print(to_markdown(summary))
    print("Validation-set return of baselines:", baselines)


if __name__ == "__main__":
    main()
