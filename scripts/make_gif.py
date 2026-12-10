"""Animated GIF of the closed-loop responses on one scenario (default: tracking).

Left: reactor temperature and jacket temperature against time, drawn
progressively. Right: the trajectory in the (C_A, T) phase plane, over the
locus of steady states. The S-curve shows the reactor being held on its
unstable middle branch.

Usage:
    python scripts/make_gif.py [--scenario tracking] [--fps 20]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from cstr_rl.model import classify, steady_state_CA, steady_state_Tc
from cstr_rl.plotting import INK, LIMIT, MUTED, ORDER, STYLE, apply_style

ROOT = Path(__file__).resolve().parents[1]
sys_path = ROOT / "scripts"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="tracking")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=3, help="simulation samples per frame")
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(sys_path))
    from make_figures import load_trajectories

    seeds = json.loads((ROOT / "results" / "tables" / "median_seeds.json").read_text())
    trajs = load_trajectories(args.scenario, seeds)
    apply_style()
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], height_ratios=[1.6, 1])
    aT, aU, aP = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    ref = next(iter(trajs.values()))
    t = ref["t"].to_numpy()

    aT.step(t, ref["T_sp"], where="post", color=INK, lw=1, label="setpoint")
    aT.axhline(375, color=LIMIT, ls=":", lw=1)
    aT.set(xlim=(0, t[-1]), ylim=(318, 395), ylabel="Reactor T [K]")
    aU.set(xlim=(0, t[-1]), ylim=(268, 332), xlabel="Time [min]", ylabel="Jacket Tc [K]")
    aT.set_title(f"Closed loop, scenario '{args.scenario}'")

    Ts = np.linspace(310, 400, 400)
    CAs = np.array([steady_state_CA(x) for x in Ts])
    stab = np.array([classify((steady_state_CA(x), x), steady_state_Tc(x)).startswith("stable") for x in Ts])
    aP.plot(np.where(stab, CAs, np.nan), Ts, color=MUTED, lw=2, label="stable steady states")
    aP.plot(np.where(~stab, CAs, np.nan), Ts, color=MUTED, lw=2, ls="--", label="unstable steady states")
    aP.axhline(375, color=LIMIT, ls=":", lw=1)
    aP.set(xlim=(0, 1), ylim=(318, 395), xlabel="C_A [mol/L]", ylabel="T [K]")
    aP.set_title("Phase plane")

    lines = {}
    for name in [n for n in ORDER if n in trajs]:
        st = STYLE[name]
        label = name + (" (median seed)" if name in seeds else "")
        lines[name] = (
            aT.plot([], [], label=label, **st)[0],
            aU.plot([], [], **st)[0],
            aP.plot([], [], **{**st, "lw": 1.2})[0],
            aP.plot([], [], "o", color=st["color"], ms=7, mec="white", mew=1.2)[0],
        )
    aT.legend(ncol=3, fontsize=8, loc="lower right")
    aP.legend(fontsize=7.5, loc="upper right")
    clock = aT.text(0.01, 0.95, "", transform=aT.transAxes, fontsize=9, color=INK, va="top")
    fig.tight_layout()

    frames = list(range(1, len(t), args.stride)) + [len(t)] * args.fps  # hold the final frame for 1 s

    def update(k: int):
        artists = []
        for name, (lT, lU, lP, dot) in lines.items():
            df = trajs[name]
            lT.set_data(df["t"][:k], np.clip(df["T"][:k], 300, 400))
            lU.set_data(df["t"][:k], df["Tc"][:k])
            lP.set_data(df["CA"][:k], np.clip(df["T"][:k], 300, 400))
            dot.set_data([df["CA"].iloc[k - 1]], [min(df["T"].iloc[k - 1], 394)])
            artists += [lT, lU, lP, dot]
        clock.set_text(f"t = {t[min(k, len(t)) - 1]:5.2f} min")
        return artists + [clock]

    anim = FuncAnimation(fig, update, frames=frames, blit=True)
    out = ROOT / "results" / "figures" / f"closed_loop_{args.scenario}.gif"
    anim.save(out, writer=PillowWriter(fps=args.fps), dpi=72)
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
