"""PID tuning for the open-loop unstable CSTR.

Classic tuning rules such as Ziegler-Nichols open-loop or SIMC assume a
stable, self-regulating process. The 350 K operating point is a saddle with
an unstable pole at +2.83 1/min, so those rules do not apply. Instead the
gains are tuned by **constrained optimization**, in the spirit of Astrom &
Hagglund's MIGO method:

    minimize   IAE + w_TV * TV(Tc)          on the nonlinear plant
    subject to the linearized loop at 350 K being closed-loop stable
               Ms = max_w |1 / (1 + C G)| <= Ms_max     (default 2.0)

The cost is computed on the nonlinear plant, with noise, rate limits and
saturation, over a *tuning* scenario (small setpoint steps and feed
disturbances) that is not used for testing. The constraint is computed on
the ZOH-discretized linearization, so the controller and plant are treated
exactly as implemented. ``Ms <= 2`` guarantees a gain margin of at least 2
and a phase margin of at least 29 degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution
from scipy.signal import cont2discrete, ss2tf

from cstr_rl.controllers.pid import PIDController, PIDGains
from cstr_rl.metrics import compute_metrics
from cstr_rl.model import NOMINAL, TC_UNSTABLE, X_UNSTABLE, CSTRParams, linearize
from cstr_rl.scenarios import Scenario
from cstr_rl.simulate import run_episode


def tuning_scenario() -> Scenario:
    """Scenario used only for PID tuning (different from all test scenarios)."""
    return Scenario(
        name="pid_tuning",
        description="Small setpoint steps and feed disturbances around 350 K (tuning only).",
        duration=10.0,
        x0=X_UNSTABLE,
        Tc0=TC_UNSTABLE,
        setpoint=[(0.0, 350.0), (0.5, 354.0), (4.0, 346.0)],
        Tf=[(0.0, 350.0), (7.0, 353.0)],
        CAf=[(0.0, 1.0), (8.5, 0.95)],
    )


def discrete_plant_tf(dt: float = 0.05, p: CSTRParams = NOMINAL) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Numerator and denominator (in z) of the ZOH plant Tc -> T at the unstable point."""
    A, B, C = linearize(X_UNSTABLE, TC_UNSTABLE, p)
    Ad, Bd, Cd, Dd, _ = cont2discrete((A, B, C, np.zeros((1, 1))), dt, method="zoh")
    num, den = ss2tf(Ad, Bd, Cd, Dd)
    return np.atleast_1d(np.squeeze(num)), den


def pid_discrete_tf(g: PIDGains, dt: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Feedback part of the discrete PID (error -> u), matching :class:`PIDController`.

    C(z) = Kp [ 1 + dt/Ti * z/(z-1) + (Td N/(Td+N dt)) (z-1)/(z-a) ],  with a = Td/(Td+N dt).
    """
    a = g.Td / (g.Td + g.N * dt)
    kd = g.Kp * g.Td * g.N / (g.Td + g.N * dt)
    ki = g.Kp * dt / g.Ti
    # Common denominator (z - 1)(z - a)
    den = np.polymul([1.0, -1.0], [1.0, -a])
    num = g.Kp * den + ki * np.polymul([1.0, 0.0], [1.0, -a]) + kd * np.polymul([1.0, -1.0], [1.0, -1.0])
    return num, den


@dataclass
class LoopAnalysis:
    """Robustness summary of the linearized discrete loop."""

    stable: bool
    Ms: float
    max_cl_pole_radius: float


def analyse_loop(g: PIDGains, dt: float = 0.05, p: CSTRParams = NOMINAL, n_freq: int = 2000) -> LoopAnalysis:
    """Closed-loop stability and maximum sensitivity of PID + linearized plant."""
    nG, dG = discrete_plant_tf(dt, p)
    nC, dC = pid_discrete_tf(g, dt)
    nL, dL = np.polymul(nG, nC), np.polymul(dG, dC)
    char = np.polyadd(dL, nL)
    radius = float(np.max(np.abs(np.roots(char))))
    w = np.linspace(1e-4, np.pi / dt, n_freq)
    z = np.exp(1j * w * dt)
    L = np.polyval(nL, z) / np.polyval(dL, z)
    Ms = float(np.max(np.abs(1.0 / (1.0 + L))))
    return LoopAnalysis(stable=radius < 1.0, Ms=Ms, max_cl_pole_radius=radius)


def tuning_cost(g: PIDGains, Ms_max: float = 2.0, w_tv: float = 0.02, seeds: tuple[int, ...] = (101, 102)) -> float:
    """Objective for the optimizer: robustness-constrained IAE + effort on the nonlinear plant."""
    la = analyse_loop(g)
    if not la.stable:
        return 1e4 + 1e3 * la.max_cl_pole_radius
    if la.Ms > Ms_max:
        return 1e3 + 100.0 * la.Ms
    sc = tuning_scenario()
    total = 0.0
    for s in seeds:
        m = compute_metrics(run_episode(PIDController(g), sc, seed=s))
        total += m["IAE"] + w_tv * m["control_TV"] + 50.0 * m["violation_time"]
    return total / len(seeds)


def tune_pid(Ms_max: float = 2.0, seed: int = 0, maxiter: int = 40, popsize: int = 12) -> tuple[PIDGains, float]:
    """Run differential evolution over (log Kp, log Ti, Td, b)."""

    def unpack(v: NDArray[np.float64]) -> PIDGains:
        return PIDGains(Kp=float(10 ** v[0]), Ti=float(10 ** v[1]), Td=float(v[2]), b=float(v[3]))

    bounds = [(-0.5, 1.5), (-1.5, 0.7), (0.0, 0.3), (0.0, 1.0)]
    res = differential_evolution(
        lambda v: tuning_cost(unpack(v), Ms_max),
        bounds,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-4,
        polish=False,
        updating="deferred",
        workers=1,
    )
    return unpack(res.x), float(res.fun)
