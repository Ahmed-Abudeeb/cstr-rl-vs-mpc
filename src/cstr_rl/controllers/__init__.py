"""Controllers: PID, nonlinear MPC and RL-policy wrapper."""

from cstr_rl.controllers.base import Controller
from cstr_rl.controllers.pid import PIDController, PIDGains

__all__ = ["Controller", "PIDController", "PIDGains", "NMPCController", "MPCConfig", "RLController"]


def __getattr__(name: str):  # lazy imports: casadi / torch are heavy
    if name in ("NMPCController", "MPCConfig"):
        from cstr_rl.controllers import mpc

        return getattr(mpc, name)
    if name == "RLController":
        from cstr_rl.controllers.rl import RLController

        return RLController
    raise AttributeError(name)
