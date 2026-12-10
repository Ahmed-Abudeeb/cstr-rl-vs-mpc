"""Figures: open-loop analysis, closed-loop responses, learning curves, metric comparison."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cstr_rl.model import (
    NOMINAL,
    classify,
    simulate_open_loop,
    steady_state_CA,
    steady_state_Tc,
    steady_states,
)

# Categorical palette in fixed slot order (checked for colour-vision deficiency
# with the dataviz validator). Line styles give a secondary encoding.
STYLE: dict[str, dict] = {
    "NMPC": dict(color="#257de0", ls="-", lw=1.8),
    "PID": dict(color="#f47230", ls="--", lw=1.6),
    "PPO": dict(color="#00b894", ls="-", lw=1.6),
    "PID+ramp": dict(color="#f2a600", ls=":", lw=1.8),
    "SAC": dict(color="#ee7fac", ls="-.", lw=1.6),
}
ORDER = ["NMPC", "PID", "PID+ramp", "PPO", "SAC"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LIMIT = "#ec4647"  # reserved for the safety limit only


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 9.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "figure.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# Open-loop analysis
# ---------------------------------------------------------------------------


def plot_open_loop(path: Path) -> None:
    """Four panels: heat balance (Van Heerden), S-curve, phase portrait, saddle perturbations."""
    apply_style()
    p = NOMINAL
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))

    # (a) Van Heerden diagram
    a = ax[0, 0]
    T = np.linspace(300, 420, 600)
    gen = np.array([p.beta * p.rate_constant(t) * steady_state_CA(t) for t in T])
    a.plot(T, gen, color=INK, lw=2, label="heat generation  β·k(T)·C_A,ss(T)")
    for Tc, c in [(290.0, "#00b894"), (300.0, "#257de0"), (310.0, "#f47230")]:
        rem = p.tau_inv * (T - p.Tf) + p.gamma * (T - Tc)
        a.plot(T, rem, color=c, lw=1.4, ls="--", label=f"heat removal, Tc = {Tc:.0f} K")
        for ss in steady_states(Tc):
            stable = classify(ss, Tc).startswith("stable")
            a.plot(
                ss[1], p.beta * p.rate_constant(ss[1]) * ss[0], "o", ms=7, mfc=c if stable else "white", mec=c, mew=1.8
            )
    a.set(xlabel="Reactor temperature T [K]", ylabel="Heat rate / (ρ Cp V)  [K/min]", ylim=(-5, 230), xlim=(300, 420))
    a.set_title("(a) Heat balance: up to three steady states")
    a.legend(loc="upper left", fontsize=8)
    a.annotate(
        "unstable saddle\n(350 K, 0.5 mol/L)",
        xy=(350, 104.6),
        xytext=(372, 40),
        fontsize=8,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=MUTED),
    )

    # (b) S-curve
    b = ax[0, 1]
    Ts = np.linspace(305, 420, 800)
    Tcs = np.array([steady_state_Tc(t) for t in Ts])
    stab = np.array(
        [classify((steady_state_CA(t), t), tc).startswith("stable") for t, tc in zip(Ts, Tcs, strict=False)]
    )
    for mask, ls, lab in [(stab, "-", "stable"), (~stab, "--", "unstable")]:
        y = np.where(mask, Ts, np.nan)
        b.plot(Tcs, y, ls=ls, color="#257de0" if ls == "-" else LIMIT, lw=2, label=f"{lab} steady states")
    b.axvline(300, color=MUTED, lw=0.8)
    b.plot([300], [350], "o", mfc="white", mec=INK, ms=8, mew=1.8)
    b.axhspan(375, 420, color=LIMIT, alpha=0.07)
    b.text(281, 377, "T > 375 K: safety limit", fontsize=8, color=INK)
    b.set(xlabel="Jacket temperature Tc [K]", ylabel="Steady-state T [K]", xlim=(280, 330), ylim=(305, 420))
    b.set_title("(b) Steady-state (S-) curve: open-loop unstable between ~335 and ~375 K")
    b.legend(loc="lower right", fontsize=8)

    # (c) Phase portrait at Tc = 300 K
    c = ax[1, 0]
    rng = np.random.default_rng(1)
    starts = [(ca, t) for ca in np.linspace(0.05, 0.95, 6) for t in (310, 330, 345, 360, 380)]
    starts += [(0.5 + d * rng.uniform(0.005, 0.02), 350 + d * rng.uniform(0.2, 1.0)) for d in (-1, 1) for _ in range(3)]
    for x0 in starts:
        _, X = simulate_open_loop(x0, 300.0, 12.0, dt=0.02)
        c.plot(X[:, 0], X[:, 1], color="#257de0", lw=0.8, alpha=0.55)
        c.plot(X[0, 0], X[0, 1], ".", color=MUTED, ms=3)
    for ss in steady_states(300.0):
        stable = classify(ss, 300.0).startswith("stable")
        c.plot(ss[0], ss[1], "o", ms=9, mfc=INK if stable else "white", mec=INK, mew=2, zorder=5)
        c.annotate(classify(ss, 300.0), xy=ss, xytext=(ss[0] + 0.05, ss[1] + 4), fontsize=8)
    c.set(xlabel="C_A [mol/L]", ylabel="T [K]", xlim=(0, 1), ylim=(300, 440))
    c.set_title("(c) Phase portrait at Tc = 300 K: everything ends cold")

    # (d) Perturbations of the saddle
    d = ax[1, 1]
    for dT, col, lab in [
        (+0.1, LIMIT, "+0.1 K: ignition, excursion, extinction"),
        (-0.1, "#257de0", "−0.1 K: extinction"),
    ]:
        t, X = simulate_open_loop((0.5, 350 + dT), 300.0, 10.0, dt=0.01)
        d.plot(t, X[:, 1], color=col, lw=1.8, label=lab)
    d.axhline(375, color=LIMIT, lw=0.8, ls=":")
    d.set(xlabel="Time [min]", ylabel="T [K]")
    d.set_title("(d) Open loop from the saddle (Tc held at 300 K)")
    d.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Exothermic CSTR (Seborg et al. parameters): steady-state multiplicity and the unstable operating point",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Closed loop
# ---------------------------------------------------------------------------


def plot_closed_loop(trajs: dict[str, pd.DataFrame], title: str, path: Path, T_max: float = 375.0) -> None:
    """Reactor temperature and jacket temperature of several controllers on one scenario."""
    apply_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    any_df = next(iter(trajs.values()))
    a1.step(any_df["t"], any_df["T_sp"], where="post", color=INK, lw=1.0, label="setpoint")
    a1.axhline(T_max, color=LIMIT, lw=1.0, ls=":")
    a1.text(any_df["t"].iloc[-1], T_max + 0.6, "safety limit 375 K", ha="right", va="bottom", fontsize=8, color=INK)
    for name in ORDER:
        if name in trajs:
            df = trajs[name]
            st = STYLE[name]
            a1.plot(df["t"], df["T"], label=_label(name, df), **st)
            a2.step(df["t"], df["Tc"], where="post", **st)
    lo = min(df["T"].min() for df in trajs.values())
    hi = max(df["T"].max() for df in trajs.values())
    a1.set_ylim(max(lo - 3, 300), min(max(hi + 3, T_max + 4), 440))
    a1.set_ylabel("Reactor T [K]")
    a1.legend(ncol=3, fontsize=8, loc="best")
    a2.set(xlabel="Time [min]", ylabel="Jacket Tc [K]")
    a1.set_title(textwrap.fill(title, 110), loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _label(name: str, df: pd.DataFrame) -> str:
    seed = df.attrs.get("agent_seed")
    return f"{name} (seed {seed}, median of 3)" if seed is not None else name


def plot_learning_curves(curves: dict[str, list[pd.DataFrame]], baselines: dict[str, float], path: Path) -> None:
    """Validation return vs environment steps (mean and min–max over seeds)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, algo in zip(axes, ["PPO", "SAC"], strict=False):
        dfs = curves.get(algo, [])
        if not dfs:
            continue
        n = min(len(d) for d in dfs)
        steps = dfs[0]["timesteps"].to_numpy()[:n]
        R = np.stack([d["val_return"].to_numpy()[:n] for d in dfs])
        st = STYLE[algo]
        for r in R:
            ax.plot(steps, r, color=st["color"], lw=0.7, alpha=0.45)
        ax.plot(steps, np.median(R, axis=0), color=st["color"], lw=2.2, label=f"{algo}: median of {len(dfs)} seeds")
        for b, v in baselines.items():
            ax.axhline(v, **{**STYLE[b], "lw": 1.3}, label=f"{b} (no training)")
        ax.set_yscale("symlog", linthresh=100)
        ticks = [-1000, -500, -200, -100, -50]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set(xlabel="Environment steps (1 step = 3 s of plant time)", ylabel="Validation return (higher is better)")
        ax.set_title(f"{algo}: return on 20 fixed validation scenarios")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(summary: pd.DataFrame, path: Path) -> None:
    """IAE and constraint-violation rate per scenario and controller family."""
    apply_style()
    scen = list(dict.fromkeys(summary["scenario"]))
    fams = [f for f in ORDER if f in set(summary["family"])]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    w = 0.8 / len(fams)
    x = np.arange(len(scen))
    for i, f in enumerate(fams):
        s = summary[summary["family"] == f].set_index("scenario").reindex(scen)
        kw = dict(color=STYLE[f]["color"], width=w * 0.92, label=f, edgecolor="white", linewidth=0.8)
        a1.bar(
            x + (i - (len(fams) - 1) / 2) * w, s["IAE"], yerr=s["IAE_std"], error_kw=dict(lw=0.8, ecolor=MUTED), **kw
        )
        a2.bar(x + (i - (len(fams) - 1) / 2) * w, 100 * s["violation_rate"], **kw)
    a1.set_yscale("log")
    a1.set_ylabel("IAE [K·min] (log scale)")
    a1.set_title("Tracking error: mean ± std over noise seeds (and 3 agent seeds for RL)")
    a1.legend(ncol=len(fams), fontsize=8, loc="upper right")
    a2.set_ylabel("Episodes with T > 375 K [%]")
    a2.set_ylim(0, 105)
    a2.set_title("Safety: share of episodes that violate the temperature limit")
    a2.set_xticks(x, scen, rotation=15)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
