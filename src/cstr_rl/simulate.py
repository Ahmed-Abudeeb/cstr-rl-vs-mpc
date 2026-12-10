"""Closed-loop simulation of any :class:`Controller` on a :class:`Scenario`."""

from __future__ import annotations

import time

import pandas as pd

from cstr_rl.controllers.base import Controller
from cstr_rl.env import CSTREnv, EnvConfig
from cstr_rl.scenarios import Scenario


def run_episode(
    controller: Controller, scenario: Scenario, seed: int = 0, config: EnvConfig = EnvConfig()
) -> pd.DataFrame:
    """Run one closed-loop episode and return the trajectory.

    The noise sequence depends only on ``seed``, so different controllers with
    the same seed see the same noise realization.

    Returns:
        A DataFrame with one row per sample (t = 0 ... duration), with columns
        ``t, CA, T, CA_meas, T_meas, T_sp, Tc, Tf, CAf, reward, compute_ms``.
        ``Tc`` on row *k* is the jacket temperature applied over
        ``[t_k, t_{k+1})``. ``compute_ms`` is the wall-clock time of the
        controller's ``act`` call.
    """
    env = CSTREnv(scenario=scenario, config=config)
    obs, info = env.reset(seed=seed)
    controller.reset(obs, info)
    rows: list[dict[str, float]] = []
    done = False
    while not done:
        t0 = time.perf_counter()
        Tc_cmd = controller.act(obs, info)
        compute_ms = 1e3 * (time.perf_counter() - t0)
        obs, reward, terminated, truncated, info_next = env.step(env.tc_to_action(Tc_cmd))
        row = {k: info[k] for k in ("t", "CA", "T", "CA_meas", "T_meas", "T_sp", "Tf", "CAf")}
        row.update({"Tc": info_next["Tc"], "Tc_cmd": Tc_cmd, "reward": reward, "compute_ms": compute_ms})
        rows.append(row)
        info = info_next
        done = terminated or truncated
    final = {k: info[k] for k in ("t", "CA", "T", "CA_meas", "T_meas", "T_sp", "Tf", "CAf")}
    final.update({"Tc": info["Tc"], "Tc_cmd": float("nan"), "reward": float("nan"), "compute_ms": float("nan")})
    # On the final row, show the last *active* setpoint rather than the next one.
    final["T_sp"] = info["T_sp_prev"]
    rows.append(final)
    df = pd.DataFrame(rows)
    df.attrs.update({"controller": controller.name, "scenario": scenario.name, "seed": seed})
    return df
