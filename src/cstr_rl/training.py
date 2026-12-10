"""Training utilities for PPO and SAC (stable-baselines3)."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from cstr_rl.env import CSTREnv
from cstr_rl.scenarios import Scenario, sample_training_scenario

#: Hyper-parameters. They are mostly SB3/RL-Zoo defaults for continuous control,
#: with smaller networks so that training runs quickly on a CPU.
HYPERPARAMS: dict[str, dict[str, Any]] = {
    "ppo": dict(
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0),
    ),
    "sac": dict(
        learning_rate=3e-4,
        buffer_size=300_000,
        batch_size=256,
        learning_starts=5_000,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[128, 128]),
    ),
}
N_ENVS = {"ppo": 8, "sac": 1}


def validation_scenarios(n: int = 20, seed: int = 12_345) -> list[Scenario]:
    """A fixed set of random scenarios for model selection (never used for testing)."""
    rng = np.random.default_rng(seed)
    return [sample_training_scenario(rng) for _ in range(n)]


def evaluate_policy_on(model: BaseAlgorithm, scenarios: list[Scenario], seed: int = 0) -> float:
    """Mean undiscounted return of the deterministic policy over ``scenarios``."""
    env = CSTREnv()
    returns = []
    for i, sc in enumerate(scenarios):
        obs, _ = env.reset(seed=seed + i, options={"scenario": sc})
        done, total = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            total += r
            done = term or trunc
        returns.append(total)
    return float(np.mean(returns))


class ValidationCallback(BaseCallback):
    """Every ``eval_freq`` env steps, score the policy on the validation set and keep the best."""

    def __init__(self, eval_freq: int, save_path: Path, log_path: Path, n_scenarios: int = 20) -> None:
        super().__init__()
        self.eval_freq = eval_freq
        self.save_path = save_path
        self.log_path = log_path
        self.scenarios = validation_scenarios(n_scenarios)
        self.best = -np.inf
        self.t_start = time.time()
        self._last = 0

    def _on_training_start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "val_return", "best_val_return", "wall_time_s"])

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.eval_freq:
            self._last = self.num_timesteps
            ret = evaluate_policy_on(self.model, self.scenarios)
            if ret > self.best:
                self.best = ret
                self.model.save(self.save_path)
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, ret, self.best, time.time() - self.t_start])
            if self.verbose:
                print(f"[{self.num_timesteps:>8d}] val return {ret:8.2f}  best {self.best:8.2f}", flush=True)
        return True


def train(
    algo: str,
    seed: int,
    total_timesteps: int,
    out_dir: Path = Path("models"),
    log_dir: Path = Path("results/training"),
    eval_freq: int = 10_000,
    verbose: int = 1,
) -> Path:
    """Train one agent and return the path of the best checkpoint (by validation return)."""
    import torch

    torch.set_num_threads(1)
    algo = algo.lower()
    cls = {"ppo": PPO, "sac": SAC}[algo]
    venv = make_vec_env(CSTREnv, n_envs=N_ENVS[algo], seed=seed)
    model = cls("MlpPolicy", venv, seed=seed, verbose=0, device="cpu", **HYPERPARAMS[algo])
    save_path = out_dir / f"{algo}_seed{seed}"
    cb = ValidationCallback(eval_freq, save_path, log_dir / f"{algo}_seed{seed}.csv")
    cb.verbose = verbose
    model.learn(total_timesteps=total_timesteps, callback=cb)
    model.save(out_dir / f"{algo}_seed{seed}_final")
    return save_path.with_suffix(".zip")
