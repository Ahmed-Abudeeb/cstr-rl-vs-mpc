"""Offset-free nonlinear MPC (CasADi + IPOPT) with an extended Kalman filter.

Formulation
-----------
Prediction model: the nominal CSTR, plus an unknown constant disturbance
``d`` [K/min] added to the energy balance::

    dT/dt = f_T(C_A, T, T_c) + d

The EKF estimates ``[C_A, T, d]`` from the noisy measurements. Because ``d``
is modelled as a random walk, any persistent model error (fouled jacket,
wrong kinetics, an unmeasured change in feed temperature or concentration)
ends up in ``d``. The MPC then plans with that correction included, which
gives offset-free tracking, much as integral action does in a PID.

At every step the controller solves::

    min   sum_k  q (T_k - T_sp)^2 + q_ca (C_A,k - C_A,ss(T_sp))^2
                 + r (Tc_k - Tc_{k-1})^2 + rho s_k^2 + rho1 s_k
    s.t.  x_{k+1} = F(x_k, Tc_k, d)                  (RK4, multiple shooting)
          Tc_min <= Tc_k <= Tc_max,  |Tc_k - Tc_{k-1}| <= dTc_max
          T_k <= T_max - margin + s_k,  s_k >= 0      (soft safety constraint)

The horizon is N = 30 steps (1.5 min, about 4 time constants of the
unstable mode). The setpoint is assumed known only at the current time,
with no preview, which is the same information the other controllers have.
The solver is warm-started from the shifted previous solution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from cstr_rl.controllers.base import Controller
from cstr_rl.model import NOMINAL, CSTRParams, rk4_step, steady_state_CA


def _casadi_rhs(x: ca.MX, u: ca.MX, d: ca.MX, p: CSTRParams) -> ca.MX:
    CA, T = x[0], x[1]
    r = p.k0 * ca.exp(-p.E_over_R / T) * CA
    dCA = p.tau_inv * (p.CAf - CA) - r
    dT = p.tau_inv * (p.Tf - T) + p.beta * r + p.gamma * (u - T) + d
    return ca.vertcat(dCA, dT)


def make_discrete_model(p: CSTRParams, dt: float, substeps: int = 3) -> ca.Function:
    """CasADi function ``F(x, u, d) -> x_next`` (RK4 with zero-order hold)."""
    x, u, d = ca.MX.sym("x", 2), ca.MX.sym("u"), ca.MX.sym("d")
    h = dt / substeps
    xn = x
    for _ in range(substeps):
        k1 = _casadi_rhs(xn, u, d, p)
        k2 = _casadi_rhs(xn + h / 2 * k1, u, d, p)
        k3 = _casadi_rhs(xn + h / 2 * k2, u, d, p)
        k4 = _casadi_rhs(xn + h * k3, u, d, p)
        xn = xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ca.Function("F", [x, u, d], [xn])


class ExtendedKalmanFilter:
    """Discrete EKF on the augmented state ``z = [C_A, T, d]``.

    The prediction uses the same stiffness-adaptive RK4 as the simulated plant
    (:func:`cstr_rl.model.rk4_step`), with ``d`` added to the energy balance,
    so it stays numerically stable during an ignition. The Jacobian of the
    one-step map is obtained by central finite differences, and estimates are
    clamped to physically meaningful ranges.
    """

    def __init__(
        self,
        p: CSTRParams = NOMINAL,
        dt: float = 0.05,
        sigma_T: float = 0.5,
        sigma_CA: float = 0.005,
        q_diag: tuple[float, float, float] = (1e-5, 0.05, 1.0),
    ) -> None:
        self.p = p
        self.dt = dt
        self.Q = np.diag(q_diag) * dt
        self.R = np.diag([sigma_CA**2, sigma_T**2])
        self.H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def _f(self, z: NDArray[np.float64], u: float) -> NDArray[np.float64]:
        CA, T = rk4_step((z[0], z[1]), u, self.dt, self.p, d_T=float(z[2]))
        return np.array([CA, T, z[2]])

    def _jac(self, z: NDArray[np.float64], u: float) -> NDArray[np.float64]:
        J = np.empty((3, 3))
        for j, h in enumerate((1e-5, 1e-3, 1e-3)):
            e = np.zeros(3)
            e[j] = h
            J[:, j] = (self._f(z + e, u) - self._f(z - e, u)) / (2 * h)
        return J

    def reset(self, CA: float, T: float, d: float = 0.0) -> None:
        self.z = np.array([CA, T, d])
        self.P = np.diag([1e-3, 1.0, 25.0])

    def update(self, y: NDArray[np.float64], u_prev: float) -> NDArray[np.float64]:
        """Predict with the input applied over the previous interval, then correct with ``y``."""
        A = self._jac(self.z, u_prev)
        z_pred = self._f(self.z, u_prev)
        P_pred = A @ self.P @ A.T + self.Q
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        z = z_pred + K @ (y - self.H @ z_pred)
        self.z = np.clip(z, [0.0, 250.0, -500.0], [2.0, 600.0, 500.0])
        P = (np.eye(3) - K @ self.H) @ P_pred
        self.P = 0.5 * (P + P.T)
        return self.z


@dataclass
class MPCConfig:
    """Tuning of the NMPC.

    The weights (r = 1, together with EKF disturbance noise Q_d = 1) were
    selected on the same 20 *validation* scenarios used to pick the RL
    checkpoints. See ``results/tables/nmpc_tuning.csv``: 16 variants were
    tried, and no test scenario was used.
    """

    horizon: int = 30
    dt: float = 0.05
    q: float = 1.0  # weight on squared temperature error [1/K^2]
    r: float = 1.0  # weight on squared move [1/K^2]
    q_ca: float = 0.0  # weight on (C_A - C_A,ss(T_sp))^2: penalizes accumulation of unreacted A
    rho: float = 1e3  # quadratic slack penalty
    rho1: float = 1e2  # linear (exact) slack penalty
    T_max: float = 375.0
    margin: float = 2.0  # back-off from T_max to absorb noise and mismatch
    Tc_min: float = 270.0
    Tc_max: float = 330.0
    dTc_max: float = 5.0
    offset_free: bool = True


class NMPCController(Controller):
    """Nonlinear MPC on the nominal model, with an EKF-based disturbance estimate."""

    name = "NMPC"

    def __init__(self, cfg: MPCConfig = MPCConfig(), model: CSTRParams = NOMINAL) -> None:
        self.cfg = cfg
        self.model = model
        self.F = make_discrete_model(model, cfg.dt)
        self.ekf = ExtendedKalmanFilter(model, cfg.dt)
        self._build()
        self.last_solve_ms = 0.0

    def _build(self) -> None:
        c, N = self.cfg, self.cfg.horizon
        opti = ca.Opti()
        X = opti.variable(2, N + 1)
        U = opti.variable(1, N)
        S = opti.variable(1, N)
        x0 = opti.parameter(2)
        u_prev = opti.parameter()
        sp = opti.parameter()
        ca_ss = opti.parameter()
        d = opti.parameter()

        cost = 0
        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            opti.subject_to(X[:, k + 1] == self.F(X[:, k], U[k], d))
            du = U[k] - (u_prev if k == 0 else U[k - 1])
            cost += c.q * (X[1, k + 1] - sp) ** 2 + c.q_ca * (X[0, k + 1] - ca_ss) ** 2
            cost += c.r * du**2 + c.rho * S[k] ** 2 + c.rho1 * S[k]
            opti.subject_to(opti.bounded(-c.dTc_max, du, c.dTc_max))
            opti.subject_to(X[1, k + 1] <= c.T_max - c.margin + S[k])
        opti.subject_to(opti.bounded(c.Tc_min, U, c.Tc_max))
        opti.subject_to(S >= 0)
        opti.subject_to(opti.bounded(0.0, X[0, :], 2.0))
        opti.minimize(cost)
        opti.solver(
            "ipopt",
            {"print_time": False, "expand": True},
            {
                "print_level": 0,
                "max_iter": 200,
                "tol": 1e-6,
                "acceptable_tol": 1e-4,
                "sb": "yes",
                "warm_start_init_point": "no",
            },
        )
        self._opti, self._X, self._U, self._S = opti, X, U, S
        self._p = {"x0": x0, "u_prev": u_prev, "sp": sp, "ca_ss": ca_ss, "d": d}

    def reset(self, obs: NDArray[np.float32], info: dict[str, Any]) -> None:
        self.ekf.reset(float(info["CA_meas"]), float(info["T_meas"]))
        self._first = True
        N = self.cfg.horizon
        self._X_guess = np.tile(np.array([[info["CA_meas"]], [info["T_meas"]]]), (1, N + 1))
        self._U_guess = np.full((1, N), float(info["Tc"]))

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> float:
        c = self.cfg
        y = np.array([info["CA_meas"], info["T_meas"]])
        if self._first:
            z = self.ekf.z
            self._first = False
        else:
            z = self.ekf.update(y, float(info["Tc"]))
        d_hat = float(z[2]) if c.offset_free else 0.0
        x_hat = np.array([np.clip(z[0], 0.0, 2.0), z[1]])

        opti = self._opti
        opti.set_value(self._p["x0"], x_hat)
        opti.set_value(self._p["u_prev"], float(info["Tc"]))
        opti.set_value(self._p["sp"], float(info["T_sp"]))
        opti.set_value(self._p["ca_ss"], steady_state_CA(float(info["T_sp"]), self.model))
        opti.set_value(self._p["d"], d_hat)
        opti.set_initial(self._X, self._X_guess)
        opti.set_initial(self._U, self._U_guess)
        opti.set_initial(self._S, 0.0)

        t0 = time.perf_counter()
        try:
            sol = opti.solve()
            Xs, Us = np.array(sol.value(self._X)), np.atleast_2d(sol.value(self._U))
        except RuntimeError:
            # If IPOPT fails, fall back to the last iterate. If that is infeasible,
            # hold the previous input (rare; counted by the solver-failure statistic).
            Xs, Us = np.array(opti.debug.value(self._X)), np.atleast_2d(opti.debug.value(self._U))
            if not np.all(np.isfinite(Us)):
                Us = np.full_like(self._U_guess, float(info["Tc"]))
                Xs = self._X_guess
        self.last_solve_ms = 1e3 * (time.perf_counter() - t0)

        # Shift the solution by one step for the next warm start.
        self._X_guess = np.hstack([Xs[:, 1:], Xs[:, -1:]])
        self._U_guess = np.hstack([Us[:, 1:], Us[:, -1:]])
        return float(Us[0, 0])
