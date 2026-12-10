"""Discrete 2-DOF PID controller with derivative filter and anti-windup."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cstr_rl.controllers.base import Controller


@dataclass
class PIDGains:
    """PID parameters in ISA (standard) form.

    Attributes:
        Kp: Proportional gain [K of Tc per K of T].
        Ti: Integral time [min].
        Td: Derivative time [min].
        b: Setpoint weight on the proportional term (0..1). Values below 1
            reduce overshoot on setpoint steps without changing disturbance
            rejection.
        N: Derivative filter constant (the filter time constant is Td/N).
        sp_ramp: Optional setpoint rate limit [K/min]. Industrial practice for
            exothermic reactors: ramp rather than step the temperature setpoint.
            ``None`` passes setpoint steps through unchanged.
    """

    Kp: float = 3.0
    Ti: float = 0.5
    Td: float = 0.05
    b: float = 1.0
    N: float = 10.0
    sp_ramp: float | None = None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PIDGains:
        d = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class PIDController(Controller):
    """Positional discrete PID acting on the measured reactor temperature.

    * Integral: forward Euler.
    * Derivative on the measurement (no derivative kick on setpoint steps),
      with a first-order filter discretized by backward difference.
    * Anti-windup by back-calculation. The integrator is corrected by the gap
      between the command it issued and what the actuator applied, which
      covers both the rate limit and the absolute bounds. The tracking time
      constant is ``Tt = sqrt(Ti Td)``, as recommended by Astrom & Hagglund.
    * Bumpless start: the bias is the jacket temperature already applied at t = 0.
    """

    name = "PID"

    def __init__(self, gains: PIDGains, dt: float = 0.05) -> None:
        self.g = gains
        self.dt = dt

    def reset(self, obs: NDArray[np.float32], info: dict[str, Any]) -> None:
        g = self.g
        self.u_bias = float(info["Tc"])
        self.y_prev = float(info["T_meas"])
        self.D = 0.0
        # Bumpless start: preload the integrator so that the first command equals the applied Tc.
        self.I = -g.Kp * (g.b * float(info["T_sp"]) - self.y_prev)
        self.u_cmd_prev: float | None = None
        self.r_filt = float(info["T_sp"])

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> float:
        g, dt = self.g, self.dt
        y, r = float(info["T_meas"]), float(info["T_sp"])
        if g.sp_ramp is not None:
            step = g.sp_ramp * dt
            self.r_filt = float(np.clip(r, self.r_filt - step, self.r_filt + step))
            r = self.r_filt

        # Back-calculation, using the Tc that the actuator applied last step.
        if self.u_cmd_prev is not None:
            Tt = max(float(np.sqrt(g.Ti * max(g.Td, 1e-6))), dt)
            self.I += dt / Tt * (float(info["Tc"]) - self.u_cmd_prev)

        P = g.Kp * (g.b * r - y)
        a = g.Td / (g.Td + g.N * dt)
        self.D = a * self.D - g.Kp * g.Td * g.N / (g.Td + g.N * dt) * (y - self.y_prev)
        u = self.u_bias + P + self.I + self.D

        self.I += g.Kp * dt / g.Ti * (r - y)
        self.y_prev = y
        self.u_cmd_prev = u
        return u
