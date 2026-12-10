"""Interactive comparison of the CSTR controllers.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cstr_rl.controllers import NMPCController, PIDController, PIDGains, RLController
from cstr_rl.metrics import compute_metrics
from cstr_rl.model import NOMINAL, steady_state_CA, steady_state_Tc
from cstr_rl.plotting import INK, LIMIT, ORDER, STYLE, apply_style
from cstr_rl.scenarios import benchmark_scenarios
from cstr_rl.simulate import run_episode

MODELS = Path(__file__).resolve().parents[1] / "models"

st.set_page_config(page_title="CSTR control: PID vs NMPC vs RL", layout="wide")
st.title("Exothermic CSTR: PID vs. nonlinear MPC vs. reinforcement learning")
st.caption(
    "Seborg et al. CSTR, held at its open-loop-unstable operating point. All controllers run through the same "
    "Gymnasium environment (sensor noise, 270–330 K actuator range, 5 K/step rate limit)."
)


@st.cache_resource
def load_controller(name: str, seed: int):
    if name == "PID":
        return PIDController(PIDGains.load(MODELS / "pid_gains.json"))
    if name == "PID+ramp":
        c = PIDController(replace(PIDGains.load(MODELS / "pid_gains.json"), sp_ramp=10.0))
        c.name = "PID+ramp"
        return c
    if name == "NMPC":
        return NMPCController()
    return RLController.load(MODELS / f"{name.lower()}_seed{seed}.zip", name=name)


scenarios = benchmark_scenarios()
with st.sidebar:
    st.header("Scenario")
    sc_name = st.selectbox("Benchmark scenario", list(scenarios), index=0)
    sc = scenarios[sc_name]
    st.write(sc.description)
    st.header("Plant overrides")
    ua = st.slider("UA factor (heat transfer)", 0.7, 1.3, round(sc.plant.UA / NOMINAL.UA, 2), 0.05)
    ef = st.slider(
        "Activation-energy factor (k(350 K) kept)", 0.85, 1.15, round(sc.plant.E_over_R / NOMINAL.E_over_R, 2), 0.01
    )
    noise = st.slider("Temperature-sensor noise σ [K]", 0.0, 3.0, float(sc.noise_T), 0.1)
    noise_seed = st.number_input("Noise seed", 0, 10_000, 1000)
    st.header("Controllers")
    chosen = st.multiselect("Controllers", ORDER, default=["NMPC", "PID", "PPO", "SAC"])
    rl_seed = st.selectbox("RL agent seed", [0, 1, 2], index=0)
    go = st.button("Run", type="primary")

plant = NOMINAL.with_ua_scaled(ua).with_activation_energy_scaled(ef)
T0 = sc.x0[1]
custom = replace(
    sc,
    plant=plant,
    noise_T=noise,
    noise_CA=noise / 100,
    x0=(steady_state_CA(T0, plant), T0) if sc.name != "tracking" else sc.x0,
    Tc0=steady_state_Tc(T0, plant) if sc.name != "tracking" else sc.Tc0,
)

if go and chosen:
    trajs, rows = {}, []
    prog = st.progress(0.0)
    for i, name in enumerate(chosen):
        ctrl = load_controller(name, int(rl_seed))
        df = run_episode(ctrl, custom, seed=int(noise_seed))
        trajs[name] = df
        rows.append({"controller": name, **compute_metrics(df)})
        prog.progress((i + 1) / len(chosen))

    apply_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    ref = next(iter(trajs.values()))
    a1.step(ref["t"], ref["T_sp"], where="post", color=INK, lw=1, label="setpoint")
    a1.axhline(375, color=LIMIT, ls=":", lw=1, label="safety limit")
    for name, df in trajs.items():
        a1.plot(df["t"], df["T"], label=name, **STYLE[name])
        a2.step(df["t"], df["Tc"], where="post", **STYLE[name])
    a1.set_ylabel("Reactor T [K]")
    a1.legend(ncol=4, fontsize=8)
    a2.set(xlabel="Time [min]", ylabel="Jacket Tc [K]")
    st.pyplot(fig)

    table = pd.DataFrame(rows).set_index("controller")[
        [
            "IAE",
            "ISE",
            "settling_time",
            "overshoot_pct",
            "violation_time",
            "max_violation",
            "control_TV",
            "compute_ms_mean",
        ]
    ]
    st.subheader("Metrics (true temperature; violation = T > 375 K)")
    st.dataframe(table.style.format("{:.2f}"))
else:
    st.info("Choose a scenario and controllers in the sidebar, then press **Run**.")
