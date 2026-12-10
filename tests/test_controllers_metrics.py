"""Tests for controllers, PID tuning analysis and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cstr_rl.controllers import PIDController, PIDGains
from cstr_rl.metrics import compute_metrics, setpoint_steps
from cstr_rl.model import NOMINAL
from cstr_rl.scenarios import Scenario
from cstr_rl.simulate import run_episode
from cstr_rl.tuning import analyse_loop, discrete_plant_tf

GAINS = PIDGains(Kp=3.0, Ti=0.67, Td=0.0, b=0.35)


def _hold(duration: float = 4.0, noise: float = 0.0) -> Scenario:
    return Scenario(
        name="hold",
        description="",
        duration=duration,
        x0=(0.5, 350.0),
        Tc0=300.0,
        setpoint=[(0.0, 350.0), (1.0, 352.0)],
        noise_T=noise,
        noise_CA=noise / 100,
    )


def test_discrete_plant_has_the_unstable_pole() -> None:
    _, den = discrete_plant_tf(0.05)
    assert np.max(np.abs(np.roots(den))) == pytest.approx(np.exp(2.834 * 0.05), rel=1e-3)


def test_loop_analysis_flags_unstable_gains() -> None:
    assert not analyse_loop(PIDGains(Kp=0.5, Ti=1.0, Td=0.0)).stable  # too little gain for an unstable plant
    la = analyse_loop(GAINS)
    assert la.stable and 1.0 < la.Ms < 2.5


def test_pid_bumpless_start() -> None:
    c = PIDController(GAINS)
    info = {"T_meas": 350.0, "T_sp": 350.0, "Tc": 300.0}
    c.reset(np.zeros(6, np.float32), info)
    assert c.act(np.zeros(6, np.float32), info) == pytest.approx(300.0)


def test_pid_stabilizes_saddle_and_tracks_small_step() -> None:
    df = run_episode(PIDController(GAINS), _hold())
    assert abs(df["T"].iloc[-1] - 352.0) < 0.2
    assert df["T"].max() < 356.0


def test_pid_setpoint_ramp_limits_reference_rate() -> None:
    from dataclasses import replace

    c = PIDController(replace(GAINS, sp_ramp=10.0))
    info = {"T_meas": 350.0, "T_sp": 350.0, "Tc": 300.0}
    c.reset(np.zeros(6, np.float32), info)
    c.act(np.zeros(6, np.float32), {**info, "T_sp": 360.0})
    assert c.r_filt == pytest.approx(350.5)


def test_nmpc_stabilizes_saddle() -> None:
    pytest.importorskip("casadi")
    from cstr_rl.controllers import NMPCController

    df = run_episode(NMPCController(), _hold(3.0, noise=0.5))
    assert abs(df["T"].iloc[-1] - 352.0) < 1.0
    assert df["compute_ms"].mean() < 200


def test_ekf_converges_to_true_state() -> None:
    pytest.importorskip("casadi")
    from cstr_rl.controllers.mpc import ExtendedKalmanFilter

    ekf = ExtendedKalmanFilter(NOMINAL)
    ekf.reset(0.45, 352.0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        z = ekf.update(np.array([0.5 + rng.normal(0, 0.005), 350.0 + rng.normal(0, 0.5)]), 300.0)
    assert abs(z[1] - 350.0) < 1.0 and abs(z[0] - 0.5) < 0.02


def _synthetic(T: np.ndarray, sp: np.ndarray, dt: float = 0.05) -> pd.DataFrame:
    n = len(T)
    return pd.DataFrame(
        {"t": np.arange(n) * dt, "T": T, "T_sp": sp, "Tc": np.full(n, 300.0), "compute_ms": 0.1, "reward": -1.0}
    )


def test_iae_of_constant_error() -> None:
    n = 101
    m = compute_metrics(_synthetic(np.full(n, 349.0), np.full(n, 350.0)))
    assert m["IAE"] == pytest.approx(1.0 * 100 * 0.05)
    assert m["ISE"] == pytest.approx(5.0)
    assert np.isnan(m["settling_time"])


def test_settling_and_overshoot_detection() -> None:
    n = 200
    sp = np.where(np.arange(n) >= 20, 360.0, 350.0)
    T = np.full(n, 350.0)
    T[20:40] = np.linspace(350, 365, 20)  # rises past the setpoint by 5 K (50 % of the step)
    T[40:60] = np.linspace(365, 360, 20)
    T[60:] = 360.0
    df = _synthetic(T, sp)
    ((i0, i1, old, new),) = setpoint_steps(df)
    assert (i0, old, new) == (20, 350.0, 360.0)
    m = compute_metrics(df)
    assert m["overshoot_pct"] == pytest.approx(50.0)
    # Within the ±1 K band from the sample where T falls below 361 K.
    first_in = 40 + int(np.argmax(np.linspace(365, 360, 20) <= 361.0))
    assert m["settling_time"] == pytest.approx((first_in - 20) * 0.05)


def test_violation_metrics() -> None:
    n = 50
    T = np.full(n, 370.0)
    T[10:20] = 378.0
    m = compute_metrics(_synthetic(T, np.full(n, 370.0)))
    assert m["violation_time"] == pytest.approx(10 * 0.05)
    assert m["max_violation"] == pytest.approx(3.0)


def test_steady_state_offset() -> None:
    n = 200  # 10 min, setpoint change at 5 min
    sp = np.where(np.arange(n) >= 100, 360.0, 350.0)
    T = np.where(np.arange(n) >= 100, 357.0, 349.0)  # 1 K, then 3 K short
    m = compute_metrics(_synthetic(T, sp))
    assert m["ss_offset"] == pytest.approx(2.0)
