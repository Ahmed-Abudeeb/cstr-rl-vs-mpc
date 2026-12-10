"""Wrapper that turns a trained stable-baselines3 policy into a :class:`Controller`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cstr_rl.controllers.base import Controller
from cstr_rl.env import EnvConfig


class RLController(Controller):
    """Deterministic policy (mean action) of a trained PPO or SAC agent.

    Args:
        model: A loaded SB3 model (``PPO`` or ``SAC``).
        name: Label used in tables and plots.
        config: The environment configuration the policy was trained with
            (used to map the normalized action back to Tc).
    """

    def __init__(self, model: Any, name: str = "RL", config: EnvConfig = EnvConfig()) -> None:
        self.model = model
        self.name = name
        self.cfg = config

    @classmethod
    def load(cls, path: str | Path, name: str | None = None) -> RLController:
        """Load a ``.zip`` saved by SB3. The algorithm is inferred from the file name."""
        from stable_baselines3 import PPO, SAC

        path = Path(path)
        algo = SAC if "sac" in path.stem.lower() else PPO
        model = algo.load(path, device="cpu")
        return cls(model, name or path.stem)

    def reset(self, obs: NDArray[np.float32], info: dict[str, Any]) -> None:
        pass

    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> float:
        action, _ = self.model.predict(obs, deterministic=True)
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        mid = 0.5 * (self.cfg.Tc_max + self.cfg.Tc_min)
        half = 0.5 * (self.cfg.Tc_max - self.cfg.Tc_min)
        return mid + half * a
