"""Gymnasium environment for temperature control of the exothermic CSTR.

Design choices
--------------
* **Action**: a normalized jacket-temperature command ``a`` in [-1, 1], mapped
  to ``Tc`` in [270, 330] K. The actuator then applies a rate limit of
  ``|dTc| <= 5 K`` per 3 s step (100 K/min), followed by the absolute bounds.
  The command is a position, not an increment, so the policy can apply
  proportional-like state feedback directly. That feedback is what stabilizes
  the saddle point.
* **Observation** (6 values, all scaled to about [-1, 1]): measured T and C_A,
  setpoint, tracking error, the Tc applied at the previous step, and the
  integral of the tracking error. The integral gives a memoryless policy
  access to integral action, which it needs to remove offsets under model
  mismatch and step disturbances.
* **Reward**: the negative sum of the absolute tracking error (on the true
  temperature), a move-suppression term on the change in Tc, and a penalty
  for exceeding the safety limit ``T_max`` (one count per step plus a part
  proportional to the excess).
* **Sensor noise**: Gaussian noise is added to both measurements.
  **Disturbances**: step changes in feed temperature and feed concentration
  set by the :class:`~cstr_rl.scenarios.Scenario`.
* No early termination. A runaway is bounded physically by the adiabatic
  temperature rise (``beta * C_A`` is at most about 209 K) and maximum
  cooling always brings the reactor back. Letting the episode continue
  teaches the agent to *recover* from an excursion. The violation penalty
  keeps such episodes much worse than any safe one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from cstr_rl.model import rk4_step
from cstr_rl.scenarios import RandomizationConfig, Scenario, sample_training_scenario


@dataclass(frozen=True)
class EnvConfig:
    """Fixed settings of the environment.

    Attributes:
        dt: Control interval [min] (0.05 min = 3 s, ~7 samples per unstable time constant).
        Tc_min, Tc_max: Absolute actuator limits [K].
        dTc_max: Maximum change of Tc per step [K].
        T_max: Safety limit on reactor temperature [K] (soft constraint).
        T_ref, T_scale: Normalization of temperatures in the observation.
        w_track, w_effort, w_violation: Reward weights.
        err_scale: Error [K] that costs 1 reward unit per step.
        integral_clip: Anti-windup clip of the integrated error [K min].
    """

    dt: float = 0.05
    Tc_min: float = 270.0
    Tc_max: float = 330.0
    dTc_max: float = 5.0
    T_max: float = 375.0
    T_ref: float = 350.0
    T_scale: float = 25.0
    w_track: float = 1.0
    w_effort: float = 0.05
    w_violation: float = 1.0
    err_scale: float = 10.0
    integral_clip: float = 5.0


class CSTREnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """Jacket-cooled exothermic CSTR with noise, disturbances and actuator limits.

    Args:
        scenario: A fixed :class:`Scenario` to run. If ``None``, a new random
            training scenario is drawn on every ``reset``. A scenario can also
            be passed per episode with ``reset(options={"scenario": s})``.
        config: Environment settings.
        randomization: Ranges for random scenarios.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: Scenario | None = None,
        config: EnvConfig = EnvConfig(),
        randomization: RandomizationConfig = RandomizationConfig(),
    ) -> None:
        super().__init__()
        self.cfg = config
        self.fixed_scenario = scenario
        self.randomization = randomization
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(6,), dtype=np.float32)
        self.scenario: Scenario | None = None

    # -- helpers ---------------------------------------------------------------
    def action_to_tc(self, action: float | NDArray[np.floating[Any]]) -> float:
        """Map a normalized action in [-1, 1] to a jacket-temperature command [K]."""
        a = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
        mid = 0.5 * (self.cfg.Tc_max + self.cfg.Tc_min)
        half = 0.5 * (self.cfg.Tc_max - self.cfg.Tc_min)
        return mid + half * a

    def tc_to_action(self, Tc: float) -> NDArray[np.float32]:
        """Inverse of :meth:`action_to_tc` (with clipping)."""
        mid = 0.5 * (self.cfg.Tc_max + self.cfg.Tc_min)
        half = 0.5 * (self.cfg.Tc_max - self.cfg.Tc_min)
        return np.array([np.clip((Tc - mid) / half, -1.0, 1.0)], dtype=np.float32)

    def _measure(self) -> None:
        assert self.scenario is not None
        self.T_meas = self.T + float(self.np_random.normal(0.0, self.scenario.noise_T))
        self.CA_meas = self.CA + float(self.np_random.normal(0.0, self.scenario.noise_CA))

    def _obs(self) -> NDArray[np.float32]:
        c = self.cfg
        T_sp = float(self._prof["T_sp"][min(self.k, self.n - 1)])
        err = T_sp - self.T_meas
        obs = np.array(
            [
                (self.T_meas - c.T_ref) / c.T_scale,
                (self.CA_meas - 0.5) / 0.5,
                (T_sp - c.T_ref) / c.T_scale,
                np.clip(err / c.err_scale, -3.0, 3.0),
                (self.Tc - 300.0) / c.T_scale,
                self.err_int / c.integral_clip,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -5.0, 5.0)

    def _info(self) -> dict[str, Any]:
        T_sp = float(self._prof["T_sp"][min(self.k, self.n - 1)])
        return {
            "t": self.k * self.cfg.dt,
            "CA": self.CA,
            "T": self.T,
            "CA_meas": self.CA_meas,
            "T_meas": self.T_meas,
            "T_sp": T_sp,
            "Tc": self.Tc,
            "Tf": float(self._prof["Tf"][min(self.k, self.n - 1)]),
            "CAf": float(self._prof["CAf"][min(self.k, self.n - 1)]),
        }

    # -- gym API -----------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if options and options.get("scenario") is not None:
            self.scenario = options["scenario"]
        elif self.fixed_scenario is not None:
            self.scenario = self.fixed_scenario
        else:
            self.scenario = sample_training_scenario(self.np_random, self.randomization)
        sc = self.scenario
        self.n = sc.n_steps(self.cfg.dt)
        self._prof = sc.profiles(self.cfg.dt)
        self.k = 0
        self.CA, self.T = float(sc.x0[0]), float(sc.x0[1])
        self.Tc = float(np.clip(sc.Tc0, self.cfg.Tc_min, self.cfg.Tc_max))
        self.err_int = 0.0
        self._measure()
        return self._obs(), self._info()

    def step(self, action: NDArray[np.floating[Any]]) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        assert self.scenario is not None, "call reset() first"
        c = self.cfg
        k = self.k
        # Actuator: rate limit, then absolute bounds.
        Tc_cmd = self.action_to_tc(action)
        Tc_prev = self.Tc
        Tc = float(np.clip(Tc_cmd, Tc_prev - c.dTc_max, Tc_prev + c.dTc_max))
        Tc = float(np.clip(Tc, c.Tc_min, c.Tc_max))
        self.Tc = Tc

        # Plant: integrate one control interval with the disturbances active.
        self.CA, self.T = rk4_step(
            (self.CA, self.T), Tc, c.dt, self.scenario.plant, CAf=self._prof["CAf"][k], Tf=self._prof["Tf"][k]
        )
        self.k += 1
        self._measure()

        # The reward is computed on the true temperature against the setpoint
        # that was active over the interval. Using the true value (available in
        # simulation) removes measurement noise from the learning signal.
        T_sp = float(self._prof["T_sp"][k])
        err = T_sp - self.T
        excess = max(0.0, self.T - c.T_max)
        r_track = c.w_track * abs(err) / c.err_scale
        r_effort = c.w_effort * ((Tc - Tc_prev) / c.dTc_max) ** 2
        r_viol = c.w_violation * ((excess > 0.0) + 0.2 * excess)
        reward = -(r_track + r_effort + r_viol)

        # Integral of the *measured* error (this is what a real controller sees), with clipping.
        T_sp_next = float(self._prof["T_sp"][min(self.k, self.n - 1)])
        self.err_int = float(
            np.clip(self.err_int + (T_sp_next - self.T_meas) * c.dt, -c.integral_clip, c.integral_clip)
        )

        truncated = self.k >= self.n
        info = self._info()
        info.update(
            {
                "r_track": r_track,
                "r_effort": r_effort,
                "r_violation": r_viol,
                "violation": excess > 0.0,
                "T_sp_prev": T_sp,
            }
        )
        return self._obs(), float(reward), False, truncated, info


def make_env(scenario: Scenario | None = None, seed: int | None = None) -> CSTREnv:
    """Construct an environment (helper for SB3's ``make_vec_env``)."""
    env = CSTREnv(scenario=scenario)
    if seed is not None:
        env.reset(seed=seed)
    return env
