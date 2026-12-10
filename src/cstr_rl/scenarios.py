"""Test scenarios and the randomized training-scenario generator.

A :class:`Scenario` specifies one closed-loop experiment in full: the initial
state, piecewise-constant setpoint and disturbance profiles, the *plant*
parameters (which can differ from the nominal model the controllers were
designed on), and the sensor-noise levels. Every controller runs through the
same :class:`~cstr_rl.env.CSTREnv`, so all of them see the same plant, noise
realization (for a given seed), actuator limits and disturbances.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from cstr_rl.model import NOMINAL, CSTRParams, steady_state_CA, steady_state_Tc, steady_states

Profile = list[tuple[float, float]]  # [(t_switch [min], value), ...], first entry at t = 0


def _evaluate_profile(profile: Profile, t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate a piecewise-constant profile at times ``t``."""
    times = np.array([p[0] for p in profile])
    values = np.array([p[1] for p in profile])
    idx = np.searchsorted(times, t, side="right") - 1
    return values[np.clip(idx, 0, len(values) - 1)]


@dataclass
class Scenario:
    """One closed-loop experiment.

    Attributes:
        name: Short identifier.
        description: Human-readable summary.
        duration: Length of the experiment [min].
        x0: Initial true state ``(C_A, T)``.
        Tc0: Jacket temperature applied before t = 0 [K].
        setpoint: Piecewise-constant reactor-temperature setpoint [K].
        Tf: Piecewise-constant feed temperature [K].
        CAf: Piecewise-constant feed concentration [mol/L].
        plant: Parameters of the simulated plant.
        noise_T: Standard deviation of temperature-sensor noise [K].
        noise_CA: Standard deviation of concentration-sensor noise [mol/L].
    """

    name: str
    description: str
    duration: float
    x0: tuple[float, float]
    Tc0: float
    setpoint: Profile
    Tf: Profile = field(default_factory=lambda: [(0.0, NOMINAL.Tf)])
    CAf: Profile = field(default_factory=lambda: [(0.0, NOMINAL.CAf)])
    plant: CSTRParams = NOMINAL
    noise_T: float = 0.5
    noise_CA: float = 0.005

    def n_steps(self, dt: float) -> int:
        """Number of control intervals."""
        return int(round(self.duration / dt))

    def profiles(self, dt: float) -> dict[str, NDArray[np.float64]]:
        """Sample setpoint and disturbances at every control step (start of interval)."""
        t = np.arange(self.n_steps(dt)) * dt
        return {
            "t": t,
            "T_sp": _evaluate_profile(self.setpoint, t + 1e-9),
            "Tf": _evaluate_profile(self.Tf, t + 1e-9),
            "CAf": _evaluate_profile(self.CAf, t + 1e-9),
        }


# ---------------------------------------------------------------------------
# Benchmark (test) scenarios
# ---------------------------------------------------------------------------

_LOW_SS = min(steady_states(300.0), key=lambda s: s[1])  # extinguished, stable branch (~324.5 K)
_MID_SS = (0.5, 350.0)  # unstable saddle
_TRACK_SP: Profile = [(0.0, _LOW_SS[1]), (1.0, 350.0), (6.0, 365.0), (11.0, 340.0)]
_MISMATCH_SP: Profile = [(0.0, 350.0), (1.0, 355.0), (5.0, 345.0)]


def _mismatch(name: str, plant: CSTRParams, desc: str) -> Scenario:
    return Scenario(
        name=name,
        description=f"Setpoint changes around the unstable point; plant {desc} vs. the controller model.",
        duration=10.0,
        # Start at the *plant's* steady state at 350 K, so that the controller
        # starts in equilibrium and the mismatch shows up in the transients.
        x0=(steady_state_CA(350.0, plant), 350.0),
        Tc0=steady_state_Tc(350.0, plant),
        setpoint=_MISMATCH_SP,
        Tf=[(0.0, 350.0), (7.0, 353.0)],
        plant=plant,
    )


def benchmark_scenarios() -> dict[str, Scenario]:
    """The fixed scenarios used for the controller comparison."""
    scen = [
        Scenario(
            name="tracking",
            description=(
                "Start on the low-conversion stable branch (324.5 K), ignite to the unstable saddle at "
                "350 K, move to 365 K (close to the 375 K limit), then back to 340 K."
            ),
            duration=15.0,
            x0=_LOW_SS,
            Tc0=300.0,
            setpoint=_TRACK_SP,
        ),
        Scenario(
            name="disturbance",
            description=(
                "Hold the unstable saddle (350 K) against feed-temperature (+5 K, then -10 K) and "
                "feed-concentration (+10 %) steps."
            ),
            duration=14.0,
            x0=_MID_SS,
            Tc0=300.0,
            setpoint=[(0.0, 350.0)],
            Tf=[(0.0, 350.0), (2.0, 355.0), (10.0, 345.0)],
            CAf=[(0.0, 1.0), (6.0, 1.1)],
        ),
        _mismatch("mismatch_UA-20", NOMINAL.with_ua_scaled(0.8), "UA -20 % (fouling)"),
        _mismatch("mismatch_UA+20", NOMINAL.with_ua_scaled(1.2), "UA +20 %"),
        _mismatch("mismatch_E+10", NOMINAL.with_activation_energy_scaled(1.10), "E +10 % (k(350 K) kept)"),
        _mismatch("mismatch_E-10", NOMINAL.with_activation_energy_scaled(0.90), "E -10 % (k(350 K) kept)"),
        Scenario(
            name="high_noise",
            description="Tracking around the unstable point with 4x sensor noise (sigma_T = 2 K).",
            duration=10.0,
            x0=_MID_SS,
            Tc0=300.0,
            setpoint=_MISMATCH_SP,
            noise_T=2.0,
            noise_CA=0.02,
        ),
    ]
    return {s.name: s for s in scen}


# ---------------------------------------------------------------------------
# Randomized training scenarios (domain randomization)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RandomizationConfig:
    """Ranges for the training-scenario generator.

    The parameter ranges are deliberately narrower than the test mismatch of
    ±20 % in UA and ±10 % in E. The test therefore checks whether the policy
    generalizes beyond the conditions it was trained on.
    """

    duration: float = 10.0
    T0_range: tuple[float, float] = (322.0, 368.0)
    sp_range: tuple[float, float] = (330.0, 368.0)
    max_sp_changes: int = 3
    ua_factor: tuple[float, float] = (0.9, 1.1)
    E_factor: tuple[float, float] = (0.95, 1.05)
    Tf_step: float = 5.0
    CAf_step: float = 0.1
    noise_T: tuple[float, float] = (0.1, 1.0)


def sample_training_scenario(rng: np.random.Generator, cfg: RandomizationConfig = RandomizationConfig()) -> Scenario:
    """Draw a random scenario: initial state, setpoints, disturbances, plant and noise."""
    T0 = float(rng.uniform(*cfg.T0_range))
    x0 = (float(np.clip(steady_state_CA(T0) + rng.normal(0, 0.02), 0.01, 1.0)), T0 + float(rng.normal(0, 1.0)))
    Tc0 = float(np.clip(steady_state_Tc(T0), 270.0, 330.0))

    n_changes = int(rng.integers(1, cfg.max_sp_changes + 1))
    times = np.sort(rng.uniform(0.3, cfg.duration - 1.5, size=n_changes))
    # Start from the initial temperature 30 % of the time (holding is a task too).
    sp0 = T0 if rng.random() < 0.3 else float(rng.uniform(*cfg.sp_range))
    setpoint: Profile = [(0.0, sp0)] + [(float(t), float(rng.uniform(*cfg.sp_range))) for t in times]

    Tf: Profile = [(0.0, 350.0)]
    if rng.random() < 0.7:
        Tf.append((float(rng.uniform(0.5, cfg.duration - 1.0)), 350.0 + float(rng.uniform(-cfg.Tf_step, cfg.Tf_step))))
    CAf: Profile = [(0.0, 1.0)]
    if rng.random() < 0.7:
        CAf.append((float(rng.uniform(0.5, cfg.duration - 1.0)), 1.0 + float(rng.uniform(-cfg.CAf_step, cfg.CAf_step))))

    plant = NOMINAL.with_ua_scaled(float(rng.uniform(*cfg.ua_factor))).with_activation_energy_scaled(
        float(rng.uniform(*cfg.E_factor))
    )
    sigma_T = float(rng.uniform(*cfg.noise_T))
    return Scenario(
        name="random",
        description="randomized training scenario",
        duration=cfg.duration,
        x0=x0,
        Tc0=Tc0,
        setpoint=setpoint,
        Tf=Tf,
        CAf=CAf,
        plant=plant,
        noise_T=sigma_T,
        noise_CA=sigma_T * 0.01,
    )
