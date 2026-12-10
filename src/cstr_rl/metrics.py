"""Closed-loop performance metrics.

All error-based metrics use the **true** reactor temperature, which is
available in simulation, rather than the noisy measurement. They score what
the process actually did, not what the sensor reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def setpoint_steps(df: pd.DataFrame) -> list[tuple[int, int, float, float]]:
    """Find setpoint changes.

    Returns:
        A list of ``(i_start, i_end, sp_old, sp_new)``, where ``i_end`` is
        the row index at which the next change (or the end of the episode)
        occurs.
    """
    sp = df["T_sp"].to_numpy()
    idx = list(np.nonzero(np.abs(np.diff(sp)) > 1e-9)[0] + 1)
    bounds = idx + [len(sp) - 1]
    return [(i, bounds[j + 1], float(sp[i - 1]), float(sp[i])) for j, i in enumerate(idx)]


def compute_metrics(df: pd.DataFrame, T_max: float = 375.0, band_abs: float = 1.0) -> dict[str, float]:
    """Compute the comparison metrics for one closed-loop trajectory.

    Args:
        df: Output of :func:`cstr_rl.simulate.run_episode`.
        T_max: Safety limit on reactor temperature [K].
        band_abs: Minimum half-width of the settling band [K]. The band is
            ``max(band_abs, 2 % of |step|)``.

    Returns:
        A dictionary with:

        * ``IAE`` [K min], ``ISE`` [K^2 min]: integrated |e| and e^2.
        * ``settling_time`` [min]: mean over setpoint steps of the time after
          which |e| stays within the band (if a step never settles, the time
          to the next step is used); NaN if there are no steps.
        * ``unsettled_steps``: number of steps that never settled.
        * ``ss_offset`` [K]: mean |e| over the last minute of each constant-setpoint
          interval that lasts at least 2 min.
        * ``overshoot_pct``: largest overshoot over the steps, in percent of
          step size.
        * ``violation_time`` [min] and ``max_violation`` [K]: time spent
          above ``T_max`` and the largest excess.
        * ``control_TV`` [K]: total variation of Tc, sum of |dTc|.
        * ``compute_ms_mean`` and ``compute_ms_max``: controller wall-clock
          time per step.
    """
    dt = float(df["t"].iloc[1] - df["t"].iloc[0])
    t = df["t"].to_numpy()
    T = df["T"].to_numpy()
    # Each row's setpoint applies over the following interval; integrate with rectangles.
    e = (df["T_sp"].to_numpy() - T)[1:]
    out: dict[str, float] = {
        "IAE": float(np.sum(np.abs(e)) * dt),
        "ISE": float(np.sum(e**2) * dt),
    }
    settle, overshoot, unsettled = [], [], 0
    for i0, i1, sp_old, sp_new in setpoint_steps(df):
        step = sp_new - sp_old
        band = max(band_abs, 0.02 * abs(step))
        err = np.abs(T[i0 : i1 + 1] - sp_new)
        outside = np.nonzero(err > band)[0]
        if len(outside) == 0:
            settle.append(0.0)
        elif outside[-1] >= len(err) - 1:
            settle.append(t[i1] - t[i0])
            unsettled += 1
        else:
            settle.append(t[i0 + outside[-1] + 1] - t[i0])
        excursion = np.sign(step) * (T[i0 : i1 + 1] - sp_new)
        overshoot.append(max(0.0, float(excursion.max())) / abs(step) * 100.0)
    out["settling_time"] = float(np.mean(settle)) if settle else float("nan")
    # Steady-state offset: mean |e| over the last minute of every constant-setpoint interval
    # (this includes the initial interval and the final one).
    sp = df["T_sp"].to_numpy()
    edges = [0, *list(np.nonzero(np.abs(np.diff(sp)) > 1e-9)[0] + 1), len(sp)]
    n_last = int(round(1.0 / dt))
    offs = [
        np.mean(np.abs(sp[b - n_last : b] - T[b - n_last : b]))
        for a_, b in zip(edges[:-1], edges[1:], strict=True)
        if b - a_ >= 2 * n_last
    ]
    out["ss_offset"] = float(np.mean(offs)) if offs else float("nan")
    out["unsettled_steps"] = float(unsettled)
    out["overshoot_pct"] = float(np.max(overshoot)) if overshoot else float("nan")
    viol = T > T_max
    out["violation_time"] = float(np.sum(viol[1:]) * dt)
    out["max_violation"] = float(max(0.0, (T - T_max).max()))
    out["control_TV"] = float(np.sum(np.abs(np.diff(df["Tc"].to_numpy()[:-1]))))
    out["compute_ms_mean"] = float(np.nanmean(df["compute_ms"]))
    out["compute_ms_max"] = float(np.nanmax(df["compute_ms"]))
    out["return"] = float(np.nansum(df["reward"]))
    return out
