"""Tune the PID by robustness-constrained optimization and save the gains.

Usage:
    python scripts/tune_pid.py [--ms-max 2.0] [--out models/pid_gains.json]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from cstr_rl.tuning import analyse_loop, tune_pid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ms-max", type=float, default=2.0, help="Upper bound on the maximum sensitivity Ms")
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--out", type=Path, default=Path("models/pid_gains.json"))
    args = ap.parse_args()

    t0 = time.time()
    gains, cost = tune_pid(Ms_max=args.ms_max, maxiter=args.maxiter)
    la = analyse_loop(gains)
    report = {
        **asdict(gains),
        "tuning": {
            "method": "differential evolution: min IAE + 0.02*TV(Tc) on nonlinear plant s.t. linear closed-loop "
            "stability and Ms <= Ms_max",
            "Ms_max": args.ms_max,
            "Ms": la.Ms,
            "max_closed_loop_pole_radius": la.max_cl_pole_radius,
            "cost": cost,
            "wall_time_s": time.time() - t0,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
