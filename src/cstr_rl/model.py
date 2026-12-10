"""First-principles model of the exothermic, jacket-cooled CSTR.

Reaction ``A -> B``, first order and irreversible, with Arrhenius kinetics. The
mass and energy balances (constant volume, constant density, perfectly mixed)
are::

    dC_A/dt = q/V (C_Af - C_A) - k(T) C_A
    dT/dt   = q/V (T_f - T) + (-dH)/(rho Cp) k(T) C_A + UA/(V rho Cp) (T_c - T)
    k(T)    = k0 exp(-E/(R T))

Units are minutes, kelvin, mol/L, litres and joules.

Parameter set
-------------
The nominal values are the classic benchmark of Seborg, Edgar, Mellichamp &
Doyle, *Process Dynamics and Control* (Wiley, 3rd ed. 2011 / 4th ed. 2016).
The same values are used in the APMonitor/Hedengren CSTR benchmark and in many
MPC tutorials. At ``T_c = 300 K`` they give three steady states. The middle
one, at ``T = 350 K`` and ``C_A = 0.5 mol/L``, is an open-loop unstable
saddle point.

Model mismatch for activation energy
------------------------------------
``E`` and ``k0`` are strongly correlated when they are fitted to rate data.
Changing ``E`` by 10 % while keeping ``k0`` fixed would change the rate at
350 K by a factor of about 12, which is not a realistic modelling error. Use
:meth:`CSTRParams.with_activation_energy_scaled` instead. It rescales ``E``
and adjusts ``k0`` so that ``k(T_ref)`` stays the same, which means only the
temperature sensitivity of the rate is wrong. This is the error that matters
for thermal stability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CSTRParams:
    """Physical parameters of the CSTR (Seborg et al. benchmark values).

    Attributes:
        q: Volumetric feed flow rate [L/min].
        V: Reactor volume [L].
        rho: Density of the reacting mixture [g/L].
        Cp: Heat capacity [J/(g K)].
        dH: Heat of reaction [J/mol] (negative means exothermic).
        E_over_R: Activation energy divided by the gas constant [K].
        k0: Pre-exponential factor [1/min].
        UA: Overall heat-transfer coefficient times area [J/(min K)].
        CAf: Nominal feed concentration [mol/L].
        Tf: Nominal feed temperature [K].
    """

    q: float = 100.0
    V: float = 100.0
    rho: float = 1000.0
    Cp: float = 0.239
    dH: float = -5.0e4
    E_over_R: float = 8750.0
    k0: float = 7.2e10
    UA: float = 5.0e4
    CAf: float = 1.0
    Tf: float = 350.0

    # Derived groups (computed on the fly so that ``replace`` stays consistent).
    @property
    def tau_inv(self) -> float:
        """Inverse residence time q/V [1/min]."""
        return self.q / self.V

    @property
    def beta(self) -> float:
        """Adiabatic temperature-rise coefficient (-dH)/(rho Cp) [K L/mol]."""
        return -self.dH / (self.rho * self.Cp)

    @property
    def gamma(self) -> float:
        """Jacket heat-removal coefficient UA/(V rho Cp) [1/min]."""
        return self.UA / (self.V * self.rho * self.Cp)

    def rate_constant(self, T: float) -> float:
        """Arrhenius rate constant k(T) [1/min]."""
        return self.k0 * math.exp(-self.E_over_R / T)

    def with_ua_scaled(self, factor: float) -> CSTRParams:
        """Return a copy with ``UA`` multiplied by ``factor`` (e.g. fouling)."""
        return replace(self, UA=self.UA * factor)

    def with_activation_energy_scaled(self, factor: float, T_ref: float = 350.0) -> CSTRParams:
        """Return a copy with ``E`` scaled while ``k(T_ref)`` is preserved.

        Args:
            factor: Multiplier on E/R (1.1 means 10 % higher activation energy).
            T_ref: Temperature at which the rate constant is held fixed [K].
        """
        new_ER = self.E_over_R * factor
        new_k0 = self.k0 * math.exp((new_ER - self.E_over_R) / T_ref)
        return replace(self, E_over_R=new_ER, k0=new_k0)


NOMINAL = CSTRParams()

#: Nominal unstable operating point (C_A [mol/L], T [K]) and jacket temperature [K].
X_UNSTABLE: tuple[float, float] = (0.5, 350.0)
TC_UNSTABLE: float = 300.0


def rhs(
    x: tuple[float, float] | FloatArray,
    Tc: float,
    p: CSTRParams = NOMINAL,
    CAf: float | None = None,
    Tf: float | None = None,
    d_T: float = 0.0,
) -> tuple[float, float]:
    """Time derivatives of the state.

    Args:
        x: State ``(C_A [mol/L], T [K])``.
        Tc: Jacket (coolant) temperature [K], the manipulated variable.
        p: Model parameters.
        CAf: Feed concentration [mol/L]. Defaults to ``p.CAf``.
        Tf: Feed temperature [K]. Defaults to ``p.Tf``.
        d_T: Additive disturbance on dT/dt [K/min] (used by the state estimator).

    Returns:
        ``(dC_A/dt, dT/dt)`` in mol/(L min) and K/min.
    """
    CA, T = float(x[0]), float(x[1])
    CAf = p.CAf if CAf is None else CAf
    Tf = p.Tf if Tf is None else Tf
    # Guard the exponential against non-physical temperatures during a runaway.
    k = p.k0 * math.exp(-p.E_over_R / max(T, 1.0))
    r = k * CA
    dCA = p.tau_inv * (CAf - CA) - r
    dT = p.tau_inv * (Tf - T) + p.beta * r + p.gamma * (Tc - T) + d_T
    return dCA, dT


def rk4_step(
    x: tuple[float, float],
    Tc: float,
    dt: float,
    p: CSTRParams = NOMINAL,
    CAf: float | None = None,
    Tf: float | None = None,
    substeps: int = 10,
    d_T: float = 0.0,
) -> tuple[float, float]:
    """Advance the state by ``dt`` with RK4 and zero-order-hold inputs.

    The sub-step is ``h = min(dt/substeps, 0.5/lambda)``, where ``lambda`` is
    a bound on the local Jacobian magnitude (flow + reaction + jacket +
    thermal feedback). During an ignition with a lot of accumulated reactant,
    T can approach the adiabatic limit (about 500 K). There ``k(T)`` reaches
    thousands of 1/min, and a fixed step would make RK4 numerically unstable.
    In normal operation the bound is never active, so the cost stays at
    ``substeps`` RK4 stages per call. Plain Python floats are used for speed:
    this function is called millions of times during RL training.
    """
    h_nom = dt / substeps
    CA, T = float(x[0]), float(x[1])
    t = 0.0
    while t < dt - 1e-12:
        k = p.k0 * math.exp(-p.E_over_R / max(T, 1.0))
        lam = p.tau_inv + k + p.gamma + p.beta * k * p.E_over_R / max(T, 1.0) ** 2 * max(CA, 0.0)
        h = min(h_nom, 0.5 / lam, dt - t)
        k1 = rhs((CA, T), Tc, p, CAf, Tf, d_T)
        k2 = rhs((CA + 0.5 * h * k1[0], T + 0.5 * h * k1[1]), Tc, p, CAf, Tf, d_T)
        k3 = rhs((CA + 0.5 * h * k2[0], T + 0.5 * h * k2[1]), Tc, p, CAf, Tf, d_T)
        k4 = rhs((CA + h * k3[0], T + h * k3[1]), Tc, p, CAf, Tf, d_T)
        CA += h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        T += h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        CA = max(CA, 0.0)  # guard against round-off below zero near full conversion
        t += h
    return CA, T


def simulate_open_loop(
    x0: tuple[float, float],
    Tc: float,
    t_final: float,
    dt: float = 0.01,
    p: CSTRParams = NOMINAL,
) -> tuple[FloatArray, FloatArray]:
    """Simulate with a constant jacket temperature.

    Returns:
        ``(t, X)`` where ``X`` has shape ``(n, 2)`` and columns ``[C_A, T]``.
    """
    n = int(round(t_final / dt))
    X = np.empty((n + 1, 2))
    X[0] = x0
    x = (float(x0[0]), float(x0[1]))
    for i in range(n):
        x = rk4_step(x, Tc, dt, p, substeps=2)
        X[i + 1] = x
    return np.linspace(0.0, n * dt, n + 1), X


# ---------------------------------------------------------------------------
# Steady-state analysis
# ---------------------------------------------------------------------------


def steady_state_CA(T: float, p: CSTRParams = NOMINAL, CAf: float | None = None) -> float:
    """C_A that satisfies the mass balance at temperature ``T``."""
    CAf = p.CAf if CAf is None else CAf
    k = p.rate_constant(T)
    return p.tau_inv * CAf / (p.tau_inv + k)


def steady_state_Tc(T: float, p: CSTRParams = NOMINAL, CAf: float | None = None, Tf: float | None = None) -> float:
    """Jacket temperature that makes ``T`` a steady state (inverse of the S-curve)."""
    Tf = p.Tf if Tf is None else Tf
    CA = steady_state_CA(T, p, CAf)
    heat_gen = p.beta * p.rate_constant(T) * CA
    return T - (p.tau_inv * (Tf - T) + heat_gen) / p.gamma


def energy_residual(T: float, Tc: float, p: CSTRParams = NOMINAL) -> float:
    """dT/dt evaluated on the mass-balance manifold C_A = C_A,ss(T)."""
    CA = steady_state_CA(T, p)
    return rhs((CA, T), Tc, p)[1]


def steady_states(
    Tc: float, p: CSTRParams = NOMINAL, T_lo: float = 280.0, T_hi: float = 520.0, n_grid: int = 4000
) -> list[tuple[float, float]]:
    """All steady states ``(C_A, T)`` for a given jacket temperature.

    The method brackets sign changes of the energy residual on a fine
    temperature grid and refines each with Brent's method.
    """
    grid = np.linspace(T_lo, T_hi, n_grid)
    res = np.array([energy_residual(T, Tc, p) for T in grid])
    roots: list[tuple[float, float]] = []
    for i in np.nonzero(np.sign(res[:-1]) != np.sign(res[1:]))[0]:
        T = brentq(energy_residual, grid[i], grid[i + 1], args=(Tc, p), xtol=1e-10)
        roots.append((steady_state_CA(T, p), T))
    return roots


def jacobian(x: tuple[float, float], Tc: float, p: CSTRParams = NOMINAL) -> FloatArray:
    """Analytical state Jacobian df/dx at ``x``."""
    CA, T = x
    k = p.rate_constant(T)
    dk_dT = k * p.E_over_R / T**2
    return np.array(
        [
            [-p.tau_inv - k, -dk_dT * CA],
            [p.beta * k, -p.tau_inv + p.beta * dk_dT * CA - p.gamma],
        ]
    )


def linearize(x: tuple[float, float], Tc: float, p: CSTRParams = NOMINAL) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Continuous-time linearization (A, B, C) with input Tc and output T."""
    A = jacobian(x, Tc, p)
    B = np.array([[0.0], [p.gamma]])
    C = np.array([[0.0, 1.0]])
    return A, B, C


def classify(x: tuple[float, float], Tc: float, p: CSTRParams = NOMINAL) -> str:
    """Label a steady state from its eigenvalues ('stable', 'saddle', ...)."""
    ev = np.linalg.eigvals(jacobian(x, Tc, p))
    n_unstable = int(np.sum(ev.real > 0))
    complex_ = bool(np.any(np.abs(ev.imag) > 1e-9))
    if n_unstable == 0:
        return "stable focus" if complex_ else "stable node"
    if n_unstable == 1:
        return "saddle (unstable)"
    return "unstable focus" if complex_ else "unstable node"
