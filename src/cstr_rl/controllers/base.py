"""Common controller interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray


class Controller(ABC):
    """A discrete-time controller that maps measurements to a jacket temperature.

    The closed-loop runner calls :meth:`reset` once with the first observation
    and info dict. It then calls :meth:`act` at every control step. ``info``
    holds the raw measurements (``T_meas``, ``CA_meas``), the setpoint
    ``T_sp`` and the jacket temperature ``Tc`` applied in the previous
    interval. ``obs`` is the normalized observation vector that RL policies
    use.
    """

    name: str = "controller"

    @abstractmethod
    def reset(self, obs: NDArray[np.float32], info: dict[str, Any]) -> None:
        """Initialize internal state at the start of an episode."""

    @abstractmethod
    def act(self, obs: NDArray[np.float32], info: dict[str, Any]) -> float:
        """Return the jacket-temperature command Tc [K] for the next interval."""
