"""Tests for the Gymnasium environment."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cstr_rl.env import CSTREnv, EnvConfig
from cstr_rl.scenarios import Scenario, benchmark_scenarios


def _quiet_hold(duration: float = 2.0, **kw) -> Scenario:
    base = dict(
        name="hold",
        description="noise-free hold at the saddle",
        duration=duration,
        x0=(0.5, 350.0),
        Tc0=300.0,
        setpoint=[(0.0, 350.0)],
        noise_T=0.0,
        noise_CA=0.0,
    )
    base.update(kw)
    return Scenario(**base)


def test_gymnasium_api_compliance() -> None:
    check_env(CSTREnv(), skip_render_check=True)


def test_spaces_and_episode_length() -> None:
    env = CSTREnv()
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    n = 0
    done = False
    while not done:
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert r <= 0.0
        n += 1
        done = term or trunc
    assert n == round(10.0 / 0.05)


def test_reset_with_same_seed_is_deterministic() -> None:
    def rollout(seed: int) -> np.ndarray:
        env = CSTREnv()
        obs, _ = env.reset(seed=seed)
        out = [obs]
        for _ in range(50):
            obs, *_ = env.step(np.array([0.1], dtype=np.float32))
            out.append(obs)
        return np.array(out)

    np.testing.assert_array_equal(rollout(3), rollout(3))
    assert not np.array_equal(rollout(3), rollout(4))


def test_actuator_rate_limit_and_bounds() -> None:
    cfg = EnvConfig()
    env = CSTREnv(scenario=_quiet_hold())
    _, info = env.reset(seed=0)
    Tc_prev = info["Tc"]
    for a in [1.0, 1.0, -1.0, -1.0, -1.0] + [-1.0] * 30:
        _, _, _, _, info = env.step(np.array([a], dtype=np.float32))
        assert abs(info["Tc"] - Tc_prev) <= cfg.dTc_max + 1e-9
        assert cfg.Tc_min <= info["Tc"] <= cfg.Tc_max
        Tc_prev = info["Tc"]
    assert info["Tc"] == pytest.approx(cfg.Tc_min)


def test_action_mapping_round_trip() -> None:
    env = CSTREnv()
    for Tc in (270.0, 300.0, 317.3, 330.0):
        assert env.action_to_tc(env.tc_to_action(Tc)) == pytest.approx(Tc, abs=1e-4)


def test_steady_state_hold_without_noise() -> None:
    """Holding Tc at its steady-state value keeps the (unstable) saddle for a short while."""
    env = CSTREnv(scenario=_quiet_hold(0.5))
    _, info = env.reset(seed=0)
    a = env.tc_to_action(300.0)
    for _ in range(10):
        _, r, _, _, info = env.step(a)
    assert abs(info["T"] - 350.0) < 0.05
    assert r > -0.01


def test_measurement_noise_level() -> None:
    sc = _quiet_hold(5.0, noise_T=1.0, noise_CA=0.01)
    env = CSTREnv(scenario=sc)
    _, info = env.reset(seed=1)
    errs = []
    # Stabilize crudely with the true state, so that the noise statistic is clean.
    for _ in range(100):
        _, _, _, _, info = env.step(env.tc_to_action(300.0 - 3.0 * (info["T"] - 350.0)))
        errs.append(info["T_meas"] - info["T"])
    assert np.std(errs) == pytest.approx(1.0, rel=0.25)


def test_disturbance_profile_is_applied() -> None:
    sc = benchmark_scenarios()["disturbance"]
    env = CSTREnv(scenario=sc)
    env.reset(seed=0)
    seen_Tf, seen_CAf = set(), set()
    done = False
    while not done:
        _, _, term, trunc, info = env.step(env.tc_to_action(300.0))
        seen_Tf.add(round(info["Tf"], 6))
        seen_CAf.add(round(info["CAf"], 6))
        done = term or trunc
    assert seen_Tf == {350.0, 355.0, 345.0}
    assert seen_CAf == {1.0, 1.1}


def test_constraint_violation_is_penalized() -> None:
    hot = _quiet_hold(0.5, x0=(0.2, 380.0), setpoint=[(0.0, 380.0)])
    env = CSTREnv(scenario=hot)
    env.reset(seed=0)
    _, r, _, _, info = env.step(env.tc_to_action(330.0))
    assert info["violation"]
    assert info["r_violation"] >= 1.0
    assert r < -1.0


def test_random_scenarios_vary_between_resets() -> None:
    env = CSTREnv()
    env.reset(seed=0)
    s1 = env.scenario
    env.reset()
    assert env.scenario is not s1
    assert s1.setpoint != env.scenario.setpoint


def test_custom_config_is_respected() -> None:
    cfg = replace(EnvConfig(), dTc_max=1.0)
    env = CSTREnv(scenario=_quiet_hold(), config=cfg)
    _, info = env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert info["Tc"] == pytest.approx(301.0)
