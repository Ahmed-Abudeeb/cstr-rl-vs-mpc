"""Train PPO and/or SAC agents on randomized CSTR scenarios.

Each (algorithm, seed) pair runs in its own process, so the runs use all CPU
cores in parallel.

Usage:
    python scripts/train_rl.py --algos ppo sac --seeds 0 1 2
    python scripts/train_rl.py --algos sac --seeds 0 --sac-steps 20000   # quick test
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _run(job: tuple[str, int, int, int]) -> tuple[str, int, float]:
    algo, seed, steps, eval_freq = job
    from cstr_rl.training import train

    t0 = time.time()
    train(algo, seed, steps, eval_freq=eval_freq, verbose=0)
    return algo, seed, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algos", nargs="+", default=["ppo", "sac"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--ppo-steps", type=int, default=1_000_000)
    ap.add_argument("--sac-steps", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    Path("models").mkdir(exist_ok=True)
    jobs = []
    for algo in args.algos:
        steps = args.ppo_steps if algo == "ppo" else args.sac_steps
        eval_freq = 25_000 if algo == "ppo" else 5_000
        jobs += [(algo, s, steps, eval_freq) for s in args.seeds]
    # Start the slow SAC jobs first.
    jobs.sort(key=lambda j: j[0] != "sac")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for algo, seed, wall in ex.map(_run, jobs):
            print(f"{algo} seed {seed}: {wall / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
