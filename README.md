# Reinforcement-learning control of an exothermic, open-loop-unstable CSTR

**PPO and SAC (stable-baselines3) vs. a robustly tuned PID vs. offset-free nonlinear MPC (CasADi/IPOPT)** on the
classic jacket-cooled CSTR, held at its *unstable* middle steady state. The comparison covers sensor noise, actuator
limits, feed disturbances and ±10–20 % model mismatch.

<p align="center"><img src="results/figures/closed_loop_tracking.gif" width="900" alt="Animated closed-loop responses"></p>

---

## 1. The problem

A first-order, irreversible, exothermic reaction A → B runs in a jacket-cooled CSTR. The controller manipulates the
jacket temperature $T_c$ to hold the reactor temperature $T$ at a setpoint:

$$\frac{dC_A}{dt} = \frac{q}{V}(C_{Af}-C_A) - k_0 e^{-E/RT} C_A$$

$$\frac{dT}{dt} = \frac{q}{V}(T_f-T) + \frac{(-\Delta H)}{\rho C_p}\,k_0 e^{-E/RT} C_A + \frac{UA}{V\rho C_p}(T_c - T)$$

**Parameters.** The benchmark set from Seborg, Edgar, Mellichamp & Doyle, *Process Dynamics and Control* (Wiley,
3rd ed. 2011 / 4th ed. 2016), also used in the APMonitor CSTR benchmark and many MPC tutorials:
q = V = 100 L(/min), ρ = 1000 g/L, Cp = 0.239 J/(g·K), −ΔH = 5×10⁴ J/mol, E/R = 8750 K, k₀ = 7.2×10¹⁰ min⁻¹,
UA = 5×10⁴ J/(min·K), C_Af = 1 mol/L, T_f = 350 K.

![Open-loop analysis](results/figures/open_loop_analysis.png)

**Why it is hard** (notebook [01](notebooks/01_model_and_open_loop.ipynb)):

| at Tc = 300 K | T [K] | C_A [mol/L] | eigenvalues [1/min] | type |
|---|---|---|---|---|
| low (extinguished) | 324.5 | 0.877 | −1.05 ± 0.54j | stable focus |
| **operating point** | **350.0** | **0.500** | **−0.45, +2.83** | **saddle (unstable)** |
| high (ignited) | 369.7 | 0.209 | +1.36 ± 1.54j | unstable focus |

* **The target is a saddle.** Deviations grow with a time constant of about 21 s. Released from it, the reactor
  either extinguishes, or it ignites, overshoots to about 430 K and then extinguishes (panel d).
* **Every high-conversion state that respects the safety limit is open-loop unstable.** The stable upper branch of
  the S-curve starts only above about 379 K, past the 375 K limit (panel b).
* **Reactant accumulation can make a runaway unrecoverable.** At 368 K with C_A = 0.5 mol/L, the reaction heat
  exceeds the jacket's *maximum* removal (dT/dt ≈ +130 K/min with Tc at its 270 K minimum). A controller that
  overshoots while unreacted A is still present cannot recover by any admissible input. This is the same
  accumulation hazard that reaction-safety practice warns about, and it is the main failure mode in the results
  below.

## 2. Method

### 2.1 Environment ([`src/cstr_rl/env.py`](src/cstr_rl/env.py)), a Gymnasium `Env`

| item | choice | why |
|---|---|---|
| control interval | 0.05 min (3 s) | about 7 samples per unstable time constant |
| action | normalized $T_c$ command ∈ [−1, 1] → [270, 330] K | a *position* command, so the policy can apply proportional-type state feedback directly, which stabilizing a saddle requires |
| actuator | rate limit 5 K/step (100 K/min), then absolute bounds | an earlier 2 K/step limit made the ignition transient infeasible for *every* controller (tested: all ran away); at 5 K/step the nominal NMPC completes it |
| observation (6) | measured T, C_A, setpoint, error, previous Tc, ∫error (clipped) | the integral gives a memoryless policy access to integral action, which offset-free control under mismatch requires |
| noise | Gaussian, σ_T = 0.5 K, σ_CA = 0.005 mol/L (4× in the noise test) | |
| disturbances | steps in feed temperature (±5–10 K) and feed concentration (±10 %) | |
| reward | $-\big[\,|e|/10 + 0.05(\Delta T_c/5)^2 + \mathbb 1(T>375) + 0.2\,(T-375)_+\big]$ | linear error gives a sharp optimum at zero error; move suppression; a per-step penalty plus an excess penalty for the safety limit |
| termination | none (fixed 200-step training episodes) | a runaway is bounded by the adiabatic rise, so the agent learns to *recover*; early termination combined with negative rewards would reward ending episodes |
| integrator | RK4 with stiffness-adaptive sub-steps | fixed-step RK4 diverged during full ignitions (k·h > 2.8 near 500 K). This bug corrupted the first training run (rewards of −10¹⁴) and is now covered by a test |

**Randomized training scenarios (domain randomization).** Each episode draws a random initial steady state between
322 and 368 K, 1–3 setpoint changes in 330–368 K, random feed steps, noise σ_T ∈ [0.1, 1] K and plant parameters
UA × U(0.9, 1.1) and E × U(0.95, 1.05). The test mismatch (UA ±20 %, E ±10 %) is deliberately **outside** this range,
so the tests measure extrapolation.

**Activation-energy mismatch is defined chemically.** Fitted (k₀, E) pairs are strongly correlated. Shifting E by
10 % with k₀ fixed would change the rate at 350 K about 12×, which no kinetic study would get wrong. The model
therefore rescales E and adjusts k₀ so that **k(350 K) is preserved** (`CSTRParams.with_activation_energy_scaled`).
Only the *temperature sensitivity* is wrong, and that is what governs thermal stability.

### 2.2 Controllers

**PID** ([`controllers/pid.py`](src/cstr_rl/controllers/pid.py), [`tuning.py`](src/cstr_rl/tuning.py)).
A discrete 2-DOF PID with derivative on measurement, a derivative filter, back-calculation anti-windup (covering
both the rate and position limits) and bumpless start. It measures **T only**.
*Tuning method.* Ziegler–Nichols, SIMC and similar FOPDT rules assume a stable process and do not apply to a saddle.
The gains are instead found by **robustness-constrained optimization**, in the spirit of Åström–Hägglund's MIGO:
differential evolution minimizes IAE + 0.02·TV(Tc) on the *nonlinear* plant, with noise and actuator limits, over a
separate tuning scenario. It is subject to closed-loop stability of the ZOH-discretized linearization at 350 K and
**Ms ≤ 2** (gain margin ≥ 2, phase margin ≥ 29°). The result is effectively a PI controller (Kp = 3.07, Ti = 0.67 min,
Td ≈ 0, b = 0.33, Ms = 1.98). The optimizer drops the D-term because sensor noise makes it cost more effort than it
gains. A **PID+ramp** variant adds a 10 K/min setpoint rate limiter, which is standard industrial practice for
exothermic reactors.

**NMPC** ([`controllers/mpc.py`](src/cstr_rl/controllers/mpc.py)). CasADi `Opti` with multiple shooting, RK4
discretization and IPOPT, warm-started from the shifted solution. The horizon is 30 steps (1.5 min, about 4 unstable
time constants). The cost is quadratic in tracking error and move size, with the soft constraint T ≤ 373 K (a 2 K
back-off) handled by an exact L1 + L2 slack penalty. It is **offset-free**: an EKF estimates [C_A, T, d], where d is
an integrating disturbance on the energy balance (Pannocchia–Rawlings), so plant/model mismatch and unmeasured feed
changes do not leave a steady offset. The setpoint is known only at the current time (no preview), the same
information the other controllers get.

**RL** ([`training.py`](src/cstr_rl/training.py)). PPO (8 parallel envs, 1 M steps) and SAC (1 env, 150 k steps)
use SB3 defaults with 2×128 MLPs, **3 seeds each**. The checkpoint kept is the one with the best return on a *fixed*
set of 20 validation scenarios, which are distinct from the training draws and from the tests. The policy is
deterministic at test time.

### 2.3 Test protocol ([`scenarios.py`](src/cstr_rl/scenarios.py), [`scripts/evaluate.py`](scripts/evaluate.py))

| scenario | what it tests |
|---|---|
| `tracking` | ignite from the stable low state (324.5 K) to the saddle at 350 K, then 365 K (10 K below the limit), then 340 K |
| `disturbance` | hold 350 K against T_f +5 K, C_Af +10 %, then T_f −10 K |
| `mismatch_UA±20` | ±5 K setpoint moves around 350 K with the plant's UA off by ±20 % (fouling / over-design) |
| `mismatch_E±10` | the same, with activation energy off by ±10 % (k(350 K) preserved) |
| `high_noise` | the same moves with σ_T = 2 K (4× nominal) |

Each controller runs each scenario with **5 noise seeds**, and every controller sees the same noise realization for
a given seed. RL rows aggregate **3 agents × 5 seeds = 15 episodes**. Metrics use the *true* temperature: IAE/ISE,
settling time (±max(1 K, 2 % of step)), overshoot, constraint violations (T > 375 K), control effort (total
variation of Tc) and wall-clock compute per step.

## 3. Results

![Closed-loop tracking](results/figures/closed_loop_tracking.png)

**Mean IAE [K·min] (share of episodes exceeding 375 K).** 5 noise seeds per cell, and 3 agents × 5 seeds for RL.
Best value per row in bold.

| scenario | NMPC | PID | PID+ramp | PPO | SAC |
|---|---|---|---|---|---|
| tracking (ignite → 350 → 365 → 340 K) | **29.1** (20 %) | 63.0 (100 %) | 103.3 (0 %) | 65.4 (**0 %**) | 82.8 (**0 %**) |
| disturbance (T_f ±, C_Af +10 %) | 14.4 (0 %) | **9.0** (0 %) | **9.0** (0 %) | 17.6 (0 %) | 38.5 (0 %) |
| UA −20 % | 33.8 (**0 %**) | 24.6 (20 %) | 43.0 (60 %) | **22.8** (20 %) | 119.3 (60 %) |
| UA +20 % | 10.4 (0 %) | **9.0** (0 %) | 13.5 (0 %) | 38.3 (0 %) | 72.9 (0 %) |
| E +10 % | **10.3** (0 %) | 14.1 (0 %) | 16.7 (0 %) | 15.8 (0 %) | 30.9 (0 %) |
| E −10 % | **8.2** (0 %) | 8.8 (0 %) | 13.4 (0 %) | 15.9 (0 %) | 24.6 (0 %) |
| 4× sensor noise | **15.9** (**0 %**) | 130.7 (100 %) | 134.9 (100 %) | 59.6 (67 %) | 38.6 (13 %) |
| **mean over scenarios** | **17.4** | 37.0 | 47.7 | 33.6 | 58.2 |
| violating episodes | **1 / 35** | 11 / 35 | 8 / 35 | 13 / 105 | 11 / 105 |
| steady-state offset [K] | **0.7** | 1.9 | 3.3 | 2.1 | 5.1 |
| control effort TV(Tc) [K] | **194** | 518 | 499 | 762 | 946 |
| CPU per step, mean [ms] | 8.0 (max ≈ 120) | <0.01 | <0.01 | 0.17 | 0.23 |
| training / tuning effort | 16 variants on validation set | 37 s of optimization | – | 5.5–6.5 min per seed (1 M steps) | 17.5 min per seed (150 k steps) |

The full table with settling time, overshoot, ISE and standard deviations is in
[`results/tables/summary.md`](results/tables/summary.md), and the per-episode raw data is in
[`raw_metrics.csv`](results/tables/raw_metrics.csv). The story with all plots is in notebook
[02](notebooks/02_results_and_discussion.ipynb).

![Metric comparison](results/figures/metrics_comparison.png)

| 4× sensor noise | UA −20 % (fouled jacket) |
|---|---|
| ![](results/figures/closed_loop_high_noise.png) | ![](results/figures/closed_loop_mismatch_UA-20.png) |

![Learning curves](results/figures/learning_curves.png)

## 4. Discussion

### Where RL wins
* **Inference is about 50× cheaper than NMPC** (0.17 ms vs 8 ms per step on average, about 120 ms worst case for
  IPOPT), with no online optimization and no solver-failure mode. With a 3 s sample time this is irrelevant here. It
  matters for fast loops, embedded hardware, or many units sharing one CPU.
* **The agents learned the accumulation hazard on their own.** On the nominal ignition-and-approach task, 30 of 30 RL
  episodes stayed below 375 K, while the PID ran away in 5/5 and the NMPC exceeded the limit once (by 1.3 K). The
  policies approach high setpoints slowly, with about 12 % overshoot.
* **PPO beats a carefully tuned PID on average** (IAE 33.6 vs 37.0), and SAC tolerates 4× noise far better than the
  PID (13 % vs 100 % of episodes violating).

### Where NMPC wins (most places)
* **Accuracy and safety**: half the IAE of the best RL algorithm and 1 violation in 35 episodes.
* **Out-of-distribution robustness.** RL was trained with UA ±10 %, E ±5 % and σ_T ≤ 1 K. Just outside those
  ranges (UA −20 %, σ_T = 2 K), PPO and SAC violated the limit in 20–67 % of episodes. The offset-free NMPC had none.
  Domain randomization only protects inside its range.
* **No offset and 4–5× less actuator movement.** The RL policies chatter (TV 762–946 K against 194 K), and part of
  their caution is settling *short* of high setpoints. PPO sits about 5 K below the 365 K target, because the clipped
  ∫e observation saturates before it can pull the temperature up.
* **No training at all**, explicit constraints, and physically meaningful tuning knobs.

### The PID is a strong, cheap baseline, until it isn't
A robustly tuned PI has the best disturbance rejection (IAE 9.0) and costs nothing to run. It fails on large
transitions, where it overshoots into the accumulation region, and under heavy noise, where noise drives the actuator
into its rate limit and the effective loop gain drops below what the unstable pole needs. Tightening to Ms ≤ 1.6 did
not fix this. A 10 K/min setpoint ramp does fix nominal tracking (0/5 violations), at the cost of a slower response.

### Sample efficiency
PPO needed **≈275 k steps (≈230 h of simulated plant time)** to match the PID on the validation scenarios. SAC needed
**30–60 k steps (25–50 h)**, so it is 5–9× more sample-efficient. Each SAC step costs about 20× more wall-clock time
because of a gradient update per step, so total training still took 3× longer (17.5 vs ≈6 min). SAC also showed a
larger spread between seeds (test IAE 41–81 across SAC seeds against 32–35 for PPO). After 1 M / 150 k steps,
neither reached the NMPC's validation return (−46 against −69 for the best agent). Because all of that experience
has to come from a simulator, **"model-free" RL still depends entirely on the model.** The NMPC uses the same model
directly.

### Safety concerns
1. **No guarantees.** The temperature limit is only a reward penalty, and violations appeared exactly when the plant
   left the training distribution.
2. **Irreversibility.** Past the accumulation point, no input recovers the reactor. On-plant exploration is out of
   the question, and deployment rests entirely on sim-to-real fidelity.
3. **Seed variance** calls for a proper validation protocol. A single training run says little.
4. **Mitigations worth trying next:** an MPC- or control-barrier-function safety filter around the policy, constrained
   RL (Lagrangian PPO), wider randomization covering the test ranges, a policy acting on EKF state estimates, and RL
   as a residual on top of PID or MPC.

### Lessons learned while building it (kept, because they are part of the result)
* A **2 K/step actuator rate limit** made the ignition transient infeasible for every controller. The limit was
  raised to 5 K/step after testing.
* **Fixed-step RK4 diverged** during full ignitions (k·h > 2.8 near 500 K) and produced rewards of −10¹⁴ that
  corrupted the first SAC runs. Stiffness-adaptive sub-stepping fixed it, and a test now guards it.
* The **first NMPC tuning ran away in 3/5 tracking episodes.** Its fast disturbance estimator turned measurement noise
  into model "corrections" that led it into the irreversible region. Re-tuning on the validation set (a slower
  estimator, more move suppression) cut validation violations from 5/20 to 2/20.
* A **C_A-accumulation penalty** in the MPC objective seemed physically well motivated but did not help on validation
  (reported in [`nmpc_tuning.csv`](results/tables/nmpc_tuning.csv)).

## 5. Limitations
* Simulation only, with a single SISO loop. The C_A measurement is assumed to be available online (in practice it
  would come from an analyzer with delay, or from a soft sensor). There is no jacket dynamics, dead time or valve
  model.
* The NMPC uses the correct model *structure*, with only parameter mismatch. Unmodelled dynamics would hurt it more.
* The RL hyper-parameters are near SB3 defaults and were not tuned, while the NMPC got a 16-variant sweep (on
  validation data). Tuning PPO/SAC could narrow the gap. 3 agent seeds and 5 noise seeds give indicative, not
  definitive, statistics.
* RL acts on raw noisy measurements, while the NMPC has an EKF. Giving the policy filtered states is an obvious next
  step.
* Timings come from a shared 4-core cloud CPU running Python, so the ratios are more meaningful than the absolute
  values.

## 6. How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU wheel
pip install -r requirements.txt && pip install -e .

pytest                                   # 34 tests: model physics, env API/limits/noise, controllers, metrics
python scripts/tune_pid.py               # ≈40 s   → models/pid_gains.json
python scripts/train_rl.py               # ≈25 min on 4 cores (3× PPO 1M steps, 3× SAC 150k steps, in parallel)
python scripts/evaluate.py               # ≈2 min   → results/tables/*
python scripts/make_figures.py           # results/figures/*.png
python scripts/make_gif.py               # results/figures/closed_loop_tracking.gif
streamlit run app/streamlit_app.py       # interactive: any controller × scenario, with mismatch/noise sliders
```

Trained agents (`models/ppo_seed*.zip`, `models/sac_seed*.zip`) and the tuned PID gains are committed, so
`evaluate.py`, the notebooks and the app run without retraining. `make all` runs the whole pipeline.

## 7. Repository layout

```
src/cstr_rl/
  model.py          CSTR ODEs, adaptive RK4, steady states, Jacobian, linearization, mismatch helpers
  env.py            Gymnasium environment (noise, disturbances, actuator limits, reward)
  scenarios.py      benchmark scenarios + randomized training-scenario generator
  controllers/      pid.py (2-DOF PID), mpc.py (EKF + CasADi NMPC), rl.py (SB3 policy wrapper)
  tuning.py         Ms-constrained PID tuning (discrete loop analysis + differential evolution)
  training.py       PPO/SAC hyper-parameters, validation-based checkpoint selection
  simulate.py       closed-loop runner; metrics.py: IAE/ISE/settling/overshoot/offset/violations/effort/CPU
  plotting.py       all figures
scripts/            tune_pid.py, train_rl.py, evaluate.py, make_figures.py, make_gif.py
notebooks/          01_model_and_open_loop.ipynb, 02_results_and_discussion.ipynb (executed)
app/                streamlit_app.py
tests/              pytest suite
models/             trained agents (best validation checkpoint per seed) + PID gains
results/            figures/, tables/, training/ (learning-curve CSVs)
```

## References
* D. E. Seborg, T. F. Edgar, D. A. Mellichamp, F. J. Doyle III, *Process Dynamics and Control*, Wiley (CSTR benchmark parameters).
* K. J. Åström, T. Hägglund, *Advanced PID Control*, ISA, 2006 (Ms-constrained tuning, back-calculation anti-windup).
* G. Pannocchia, J. B. Rawlings, "Disturbance models for offset-free model-predictive control", *AIChE J.* 49 (2003).
* J. A. E. Andersson et al., "CasADi: a software framework for nonlinear optimization and optimal control", *Math. Prog. Comp.* 11 (2019).
* A. Raffin et al., "Stable-Baselines3: Reliable reinforcement learning implementations", *JMLR* 22 (2021).
* J. Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347 (2017); T. Haarnoja et al., "Soft Actor-Critic", ICML (2018).
* C. M. van Heerden, "Autothermic processes", *Ind. Eng. Chem.* 45 (1953) (heat-balance stability diagram).

## License
MIT
