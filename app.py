"""
app.py: LEO -> GEO Transfer Lab
================================
A local web UI to run and inspect every part of the project.

    streamlit run app.py

Each "Run" button launches the real command-line script (the same code the
README pipeline uses) with the settings you pick, streams its output live,
then loads the saved results from results/ and plots them.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data_config as cfg
import ui_theme as ui

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
PY = sys.executable
HAS_DATA = (ROOT / "data" / "csv_output" / "de440s" / "moon_trajectory.csv").exists()
DAY = cfg.DAY

COLORS = ui.SERIES
PERT_LABELS = {"none": "None (ideal two-body)", "j2": "Earth J2 only", "full": "J2 + Moon + Sun (DE440s)"}

st.set_page_config(page_title="TRANSFER/LAB · LEO→GEO", page_icon="🛰️", layout="wide")
st.html(ui.CSS)
ui.register_plotly_template()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def run_script(cmd: list[str], on_line=None, height: int = 320) -> tuple[int, str, float]:
    """Run a project script, streaming its output into the page. Returns (code, output, seconds)."""
    log_box = st.empty()
    lines: list[str] = []
    t0 = time.perf_counter()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env, encoding="utf-8", errors="replace")
    last = 0.0
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        if on_line is not None:
            on_line(line)
        now = time.perf_counter()
        if now - last > 0.25:
            log_box.code("\n".join(lines[-60:]), language="text", height=height, wrap_lines=True)
            last = now
    proc.wait()
    elapsed = time.perf_counter() - t0
    log_box.code("\n".join(lines[-60:]), language="text", height=height, wrap_lines=True)
    return proc.returncode, "\n".join(lines), elapsed


def report_run(code: int, seconds: float, what: str):
    if code == 0:
        st.success(f"{what} finished in {seconds:.1f} s")
    else:
        st.error(f"{what} failed (exit code {code}). See the log above.")


def load_npz(path: Path):
    return np.load(path, allow_pickle=True) if path.exists() else None


def fmt_time(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%d %b %Y, %H:%M")


def common_args(case: str, tf_days: float) -> list[str]:
    args = ["--case", case]
    if tf_days > 0:
        args += ["--tf-days", f"{tf_days:g}"]
    return args


def pert_args(pert: str, epoch: str) -> list[str]:
    return [] if pert == "none" else ["--pert", pert, "--epoch", epoch]


def style_titles(fig):
    """Subplot titles in the lab's small, wide-tracked uppercase."""
    for ann in fig.layout.annotations:
        ann.text = ann.text.upper()
    fig.update_annotations(font=dict(family=ui.FONT_MONO, size=10, color=ui.GREY))


def fig_controls_states(t_s, X, U, name, mode="linear", t_u=None, extra=None):
    """2x2 plotly figure: thrust components, |T|, radius, mass."""
    t_d = np.asarray(t_s) / DAY
    t_u = t_d if t_u is None else np.asarray(t_u) / DAY
    shape = "hv" if mode == "zoh" else "linear"
    c = COLORS.get(name, "#444")
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.1, horizontal_spacing=0.08,
                        subplot_titles=("Thrust components [N]", "Thrust magnitude [N]",
                                        "Radius [km]", "Mass [kg]"))
    fig.add_trace(go.Scatter(x=t_u, y=U[0], name="T_r", line=dict(color="#9a9a9a", shape=shape, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=t_u, y=U[1], name="T_θ", line=dict(color=c, shape=shape)), 1, 1)
    fig.add_trace(go.Scatter(x=t_u, y=np.hypot(U[0], U[1]), name="|T|", showlegend=False,
                             line=dict(color=c, shape=shape)), 1, 2)
    fig.add_hline(y=cfg.T_MAX, line_dash="dot", line_color=ui.RED, row=1, col=2,
                  annotation_text="T_max", annotation_position="top left")
    fig.add_trace(go.Scatter(x=t_d, y=X[0] / 1e3, name=f"{name} r", line=dict(color=c)), 2, 1)
    if X.shape[0] > 4:
        fig.add_trace(go.Scatter(x=t_d, y=X[4], name="mass", showlegend=False, line=dict(color=c)), 2, 2)
    if extra:
        for tr, row, col in extra:
            fig.add_trace(tr, row, col)
    fig.update_xaxes(title_text="time [days]", row=2)
    style_titles(fig)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.12))
    return fig


def fig_losses(hist: dict):
    fig = make_subplots(rows=1, cols=4, subplot_titles=("Total", "ODE residual", "Boundary", "Fuel fraction"))
    for i, key in enumerate(("total", "ode", "bc", "fuel")):
        y = np.abs(np.asarray(hist[key], dtype=float))
        fig.add_trace(go.Scatter(x=np.asarray(hist["step"]), y=np.where(y > 0, y, np.nan),
                                 line=dict(color=ui.RED, width=1.2), showlegend=False), 1, i + 1)
        fig.update_yaxes(type="log", row=1, col=i + 1)
    fig.update_xaxes(title_text="iteration")
    style_titles(fig)
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def show_figures(folder: Path, names: list[str]):
    found = [folder / n for n in names if (folder / n).exists()]
    if not found:
        st.info("No figures yet. Run the evaluation above.")
        return
    for f in found:
        st.image(str(f), caption=f"{f.relative_to(ROOT)} · {fmt_time(f)}", width="stretch")


# --------------------------------------------------------------------------
# Sidebar: global settings
# --------------------------------------------------------------------------
with st.sidebar:
    st.html(ui.sidebar_brand_html())
    case = st.selectbox("Scenario", list(cfg.SCENARIOS),
                        format_func=lambda k: {"leo_geo": "LEO → GEO (mission)",
                                               "close_test": "Close-orbit test (7000 → 7050 km)"}.get(k, k))
    sc = cfg.SCENARIOS[case]
    tf_days = st.number_input("Transfer time override [days]", min_value=0.0, value=0.0, step=1.0,
                              help=f"0 keeps the scenario default ({sc.t_f/DAY:g} days). "
                                   "Use the same value for every solver before comparing.")
    pert_options = ["none", "j2", "full"] if HAS_DATA else ["none", "j2"]
    pert = st.selectbox("Perturbations (Hard solvers)", pert_options, format_func=PERT_LABELS.get,
                        help="Applies to Hard NLP, Hard PINN and Compare. The Easy QP is always the "
                             "linearized two-body model.")
    epoch_date = st.date_input("Departure date (UTC)", value=dt.date(2027, 1, 1),
                               min_value=dt.date(1900, 1, 1), max_value=dt.date(2149, 1, 1),
                               disabled=pert != "full",
                               help="Sets where the Moon and Sun are (DE440s ephemeris).")
    epoch = f"{epoch_date.isoformat()}T00:00:00"
    t_f = tf_days * DAY if tf_days > 0 else sc.t_f
    dv_ideal = abs(np.sqrt(cfg.MU_EARTH / sc.r_init) - np.sqrt(cfg.MU_EARTH / sc.r_target))
    st.html(ui.kv_html([("Orbit", f"{sc.r_init/1e3:,.0f} → {sc.r_target/1e3:,.0f} km"),
                        ("Duration", f"{t_f/DAY:g} d"), ("Thrust", f"{cfg.T_MAX:g} N"),
                        ("Mass", f"{cfg.M0:g} kg"), ("Isp", f"{cfg.ISP:g} s"),
                        ("Ideal Δv", f"{dv_ideal:,.0f} m/s"), ("Physics", pert.upper())]))
    if not HAS_DATA:
        st.warning("DE440s data not found in data/, so Moon/Sun options are hidden.")

suffix = "" if pert == "none" else f"_{pert}"
tag = f"{case}{suffix}"

import dataclasses as _dc  # noqa: E402
st.html(ui.hero_html(_dc.replace(sc, epoch_utc=epoch), t_f / DAY, dv_ideal))

tabs = st.tabs(["01 · Checks", "02 · Easy QP", "03 · Hard NLP", "04 · Hard PINN", "05 · Compare",
                "06 · Perturbations", "07 · Results"])

# --------------------------------------------------------------------------
# 1. Checks
# --------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Automated checks")
    st.write("Start here. The test suite checks the physics and every solver in under a minute.")
    c1, c2, c3 = st.columns(3)
    which = None
    if c1.button("Run test suite", type="primary", width="stretch"):
        which = ("Test suite", [PY, "-m", "pytest", "-q", "-rs", "tests"])
    if c2.button("Linearization self-check", width="stretch"):
        which = ("Self-check", [PY, "data_config.py"])
    if c3.button("Ephemeris check", width="stretch", disabled=not HAS_DATA):
        which = ("Ephemeris check", [PY, "ephemeris.py"])
    if which:
        code, out, secs = run_script(which[1])
        if which[0] == "Test suite":
            m = re.search(r"(\d+) passed", out)
            f = re.search(r"(\d+) failed", out)
            s = re.search(r"(\d+) skipped", out)
            cols = st.columns(3)
            cols[0].metric("Passed", m.group(1) if m else 0)
            cols[1].metric("Failed", f.group(1) if f else 0)
            cols[2].metric("Skipped", s.group(1) if s else 0)
        report_run(code, secs, which[0])

    st.divider()
    st.subheader("What the tests cover")
    st.markdown(
        "- The linearized **A** matrix matches the Jacobian of the nonlinear equations "
        "(and uses **n²**, so nearby circular orbits are equilibria).\n"
        "- The spiral initial guess actually flies to the target orbit.\n"
        "- The **Easy QP** solves, respects the thrust bound, and matches the true dynamics on the close-orbit test.\n"
        "- The **NLP** Jacobians match finite differences (with and without perturbations) "
        "and SLSQP reaches the known fuel of 0.911 kg on the close-orbit test.\n"
        "- The **PINN** always outputs r > 0, m > m_dry and |T| < T_max, and its loss and gradients are finite.\n"
        "- The DE440s epoch conversion, Moon distance, orbit-averaged forcing and torch/numpy agreement."
    )

# --------------------------------------------------------------------------
# 2. Easy QP
# --------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Easy problem: linearized convex QP (CVXPY)")
    st.caption("min Σ (T_r² + T_θ²) subject to x_{k+1} = A x_k + B u_k, circular start and end, |T_r|, |T_θ| ≤ T_max")
    c1, c2, c3, c4 = st.columns(4)
    solver = c1.selectbox("Solver", ["CLARABEL", "OSQP"], help="OSQP is much slower on these problems.")
    method = c2.selectbox("Discretization", ["zoh", "euler"],
                          help="ZOH is exact. Forward Euler fails on long horizons.")
    N_qp = c3.number_input("Steps N (0 = default)", min_value=0, value=0, step=100)
    nl_check = c4.toggle("Nonlinear check", value=True, help="Fly the thrust through the true dynamics.")
    if st.button("Run Easy QP", type="primary"):
        cmd = [PY, "solve_easy_qp.py", *common_args(case, tf_days), "--solver", solver, "--method", method]
        if N_qp:
            cmd += ["--N", str(N_qp)]
        if not nl_check:
            cmd.append("--no-nonlinear-check")
        report_run(*run_script(cmd)[::2], "Easy QP")

    d = load_npz(RESULTS / f"easy_qp_{case}.npz")
    if d is None:
        st.info("No Easy QP result for this scenario yet.")
    else:
        st.caption(f"Latest result: results/easy_qp_{case}.npz · {fmt_time(RESULTS / f'easy_qp_{case}.npz')}")
        m = st.columns(4)
        m[0].metric("Σ T² (objective)", f"{float(d['objective_sum_T2_N2']):.4g} N²")
        m[1].metric("Δv", f"{float(d['delta_v_m_s']):,.1f} m/s")
        m[2].metric("Propellant (estimate)", f"{float(d['propellant_kg_est']):.2f} kg")
        if "nonlinear_r_error_m" in d.files:
            m[3].metric("Nonlinear final r error", f"{float(d['nonlinear_r_error_m'])/1e3:+,.2f} km",
                        help="How far the same thrust lands from the target under the true dynamics.")
        X = d["X_abs"]
        extra = []
        Xn = d["X_nonlinear"]
        if Xn.dtype != object and Xn.ndim == 2:
            extra.append((go.Scatter(x=d["t"] / DAY, y=cfg.to_si(Xn[0], "length") / 1e3,
                                     name="true nonlinear rollout", line=dict(color=COLORS["rollout"])), 2, 1))
            extra.append((go.Scatter(x=d["t"] / DAY, y=cfg.to_si(Xn[4], "mass"), name="rollout mass",
                                     showlegend=False, line=dict(color=COLORS["rollout"])), 2, 2))
        st.plotly_chart(fig_controls_states(d["t"], X, d["U"], "Easy QP", mode="zoh", t_u=d["t"][:-1],
                                            extra=extra), key="qp_plot")
        if case == "leo_geo":
            st.warning("Linearizing about one radius cannot describe a 6× change in radius, so on LEO → GEO "
                       "the QP thrust does not reach GEO under the true dynamics. Use the close-orbit "
                       "test to see the QP agree with the real physics.")

# --------------------------------------------------------------------------
# 3. Hard NLP
# --------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Hard problem: trapezoidal collocation + SLSQP")
    st.caption(f"Minimize fuel with the full nonlinear dynamics · perturbations: {PERT_LABELS[pert]}")
    c1, c2, c3, c4 = st.columns(4)
    N_nlp = c1.number_input("Intervals N", min_value=10, max_value=400, value=150, step=10,
                            help="Larger N is more accurate but slower (SLSQP is dense).")
    init = c2.selectbox("Initial guess", ["spiral", "linear", "easy_qp"])
    maxiter = c3.number_input("Max iterations", min_value=10, value=500, step=50)
    ftol = c4.select_slider("Tolerance", options=[1e-5, 1e-6, 1e-7, 1e-8, 1e-9], value=1e-7,
                            format_func=lambda v: f"{v:.0e}")
    if st.button("Run Hard NLP", type="primary"):
        cmd = [PY, "solve_hard_nlp.py", *common_args(case, tf_days), "--N", str(N_nlp), "--init", init,
               "--maxiter", str(maxiter), "--ftol", str(ftol), *pert_args(pert, epoch)]
        report_run(*run_script(cmd)[::2], "Hard NLP")

    path = RESULTS / f"hard_nlp_{tag}.npz"
    d = load_npz(path)
    if d is None:
        st.info(f"No Hard NLP result for '{tag}' yet.")
    else:
        st.caption(f"Latest result: {path.relative_to(ROOT)} · {fmt_time(path)}")
        m = st.columns(4)
        m[0].metric("Converged", "yes" if bool(d["success"]) else "no", help=str(d["message"]))
        m[1].metric("Fuel", f"{float(d['fuel_kg']):.3f} kg")
        m[2].metric("Max constraint violation", f"{float(d['max_scaled_constraint']):.1e}")
        m[3].metric("Solve time", f"{float(d['solve_time_s']):.1f} s")
        st.plotly_chart(fig_controls_states(d["t"], d["X"], d["U"], "Hard NLP"), key="nlp_plot")

# --------------------------------------------------------------------------
# 4. Hard PINN
# --------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Hard problem: physics-informed neural network")
    st.caption(f"Network τ ↦ (states, controls), physics enforced through autograd residuals · "
               f"perturbations: {PERT_LABELS[pert]}")
    preset = st.segmented_control("Training budget", ["Quick test (~1 min)", "Default (~4 min)", "Custom"],
                                  default="Quick test (~1 min)")
    presets = {"Quick test (~1 min)": (1500, 100), "Default (~4 min)": (6000, 300)}
    a_def, l_def = presets.get(preset, (6000, 300))
    custom = preset == "Custom"
    c1, c2, c3, c4 = st.columns(4)
    adam = c1.number_input("Adam steps", 100, 50000, a_def, 500, disabled=not custom)
    lbfgs = c2.number_input("L-BFGS iterations", 0, 2000, l_def, 20, disabled=not custom)
    width = c3.select_slider("Width", [32, 64, 128, 256], 128, disabled=not custom)
    depth = c4.select_slider("Depth", [2, 3, 4, 5, 6], 4, disabled=not custom)
    with st.expander("Loss weights and collocation"):
        c1, c2, c3, c4, c5 = st.columns(5)
        M = c1.number_input("Collocation points", 200, 10000, 2000, 200)
        lr = c2.select_slider("Learning rate", [1e-4, 3e-4, 1e-3, 3e-3], 1e-3, format_func=lambda v: f"{v:g}")
        w_fuel = c3.number_input("w_fuel", 0.0, 100.0, 1.0)
        w_phys = c4.select_slider("w_phys", [1e3, 1e4, 1e5, 1e6], 1e5, format_func=lambda v: f"{v:.0e}")
        w_bc = c5.select_slider("w_BC", [1e3, 1e4, 1e5, 1e6], 1e5, format_func=lambda v: f"{v:.0e}")
        st.caption("Weak physics weights (1e3) let the fuel term bend the physics: the PINN reports less "
                   "fuel but misses GEO in the true rollout. Try it and check the Compare tab.")

    if st.button("Train Hard PINN", type="primary"):
        prog = st.progress(0.0, text="Starting…")
        chart = st.empty()
        hist = {"step": [], "total": [], "fuel": [], "ode": [], "bc": []}
        pat = re.compile(r"(adam|lbfgs)\s+(\d+)\s+total\s+(\S+)\s+fuel\s+(\S+)\s+ode\s+(\S+)\s+bc\s+(\S+)")
        state = {"last_plot": 0.0}

        def on_line(line):
            mt = pat.search(line)
            if not mt:
                return
            phase, k = mt.group(1), int(mt.group(2))
            step = k if phase == "adam" else adam + k
            for key, val in zip(("total", "fuel", "ode", "bc"), mt.groups()[2:]):
                hist[key].append(float(val))
            hist["step"].append(step)
            frac = (k / adam * 0.85) if phase == "adam" else 0.85 + 0.15 * min(1.0, k / max(lbfgs, 1))
            prog.progress(min(frac, 1.0), text=f"{phase.upper()} {k} · fuel fraction {float(mt.group(4)):.5f}")
            if time.perf_counter() - state["last_plot"] > 1.0 and len(hist["step"]) > 1:
                chart.plotly_chart(fig_losses(hist), key=f"live_{len(hist['step'])}")
                state["last_plot"] = time.perf_counter()

        cmd = [PY, "solve_hard_pinn.py", *common_args(case, tf_days), "--adam-steps", str(adam),
               "--lbfgs-iters", str(lbfgs), "--width", str(width), "--depth", str(depth), "--M", str(M),
               "--lr", str(lr), "--w-fuel", str(w_fuel), "--w-phys", str(w_phys), "--w-bc", str(w_bc),
               "--log-every", "100", *pert_args(pert, epoch)]
        code, _, secs = run_script(cmd, on_line=on_line, height=220)
        prog.progress(1.0, text="Done" if code == 0 else "Failed")
        report_run(code, secs, "PINN training")

    path = RESULTS / f"hard_pinn_{tag}.npz"
    d = load_npz(path)
    if d is None:
        st.info(f"No Hard PINN result for '{tag}' yet.")
    else:
        st.caption(f"Latest result: {path.relative_to(ROOT)} · {fmt_time(path)}")
        m = st.columns(4)
        m[0].metric("Fuel", f"{float(d['fuel_kg']):.3f} kg")
        m[1].metric("Final r error (own trajectory)", f"{float(d['final_r_error_m'])/1e3:+.3f} km")
        m[2].metric("Max v_r residual", f"{float(d['max_ode_residual_normalised'][2]):.1e}",
                    help="Largest radial-velocity ODE residual, in units of the max thrust acceleration.")
        m[3].metric("Training time", f"{float(d['solve_time_s']):.0f} s")
        st.plotly_chart(fig_controls_states(d["t"], d["X"], d["U"], "Hard PINN"), key="pinn_plot")
        hist = {"step": np.arange(len(d["loss_total"])), "total": d["loss_total"], "fuel": d["loss_fuel"],
                "ode": d["loss_ode"], "bc": d["loss_bc"]}
        st.markdown("**Training history**")
        st.plotly_chart(fig_losses(hist), key="pinn_hist")
        st.caption("A low loss is not proof of a good answer: use the Compare tab to fly the PINN's thrust "
                   "through the true dynamics.")

# --------------------------------------------------------------------------
# 5. Compare
# --------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Compare all solvers against the true physics")
    st.write("Flies each solver's thrust through the full nonlinear dynamics"
             + ("" if pert == "none" else f" with {PERT_LABELS[pert]} (un-averaged)")
             + " and measures how far it lands from the target orbit.")
    c1, c2 = st.columns([1, 1])
    rk = c1.selectbox("Integrator", ["RK45", "DOP853"], help="DOP853 is faster at tight tolerances.")
    rtol = c2.select_slider("Integrator tolerance", [1e-7, 1e-8, 1e-9, 1e-10], 1e-9, format_func=lambda v: f"{v:.0e}")
    b1, b2 = st.columns(2)
    run_eval = b1.button("Run evaluation", type="primary", width="stretch")
    run_all = b2.button("Run full pipeline (QP → NLP → quick PINN → evaluate)", width="stretch")
    if run_all:
        steps = [
            ("Easy QP", [PY, "solve_easy_qp.py", *common_args(case, tf_days)]),
            ("Hard NLP", [PY, "solve_hard_nlp.py", *common_args(case, tf_days), *pert_args(pert, epoch)]),
            ("Hard PINN (quick)", [PY, "solve_hard_pinn.py", *common_args(case, tf_days), "--adam-steps", "1500",
                                   "--lbfgs-iters", "100", *pert_args(pert, epoch)]),
        ]
        for name, cmd in steps:
            with st.status(f"{name}…", expanded=False) as box:
                code, _, secs = run_script(cmd, height=200)
                box.update(label=f"{name}: {'done' if code == 0 else 'failed'} in {secs:.0f} s",
                           state="complete" if code == 0 else "error")
            if code != 0:
                st.error(f"{name} failed; stopping.")
                break
        else:
            run_eval = True
    if run_eval:
        cmd = [PY, "evaluate_and_plot.py", "--case", case, "--rk-method", rk, "--rtol", str(rtol),
               "--n-plot", "50000", "--dpi", "150", *pert_args(pert, epoch)]
        with st.status("Evaluating (nonlinear rollouts)…", expanded=True) as box:
            code, _, secs = run_script(cmd, height=200)
            box.update(label=f"Evaluation {'done' if code == 0 else 'failed'} in {secs:.0f} s",
                       state="complete" if code == 0 else "error")

    table = RESULTS / f"comparison_table_{tag}.csv"
    if table.exists():
        st.caption(f"{table.relative_to(ROOT)} · {fmt_time(table)}")
        df = pd.read_csv(table).set_index("Method").T
        st.dataframe(df.style.format("{:.4g}"), width="stretch")
        st.caption("'Solution' columns are each solver's own claim; 'true rollout' columns are what actually "
                   "happens when its thrust is flown through the real dynamics.")
    else:
        st.info(f"No comparison for '{tag}' yet. Run the solvers, then the evaluation.")
    show_figures(FIGS / tag, ["trajectory_2d.png", "controls_and_mass.png", "pinn_convergence.png"])

# --------------------------------------------------------------------------
# 6. Perturbations
# --------------------------------------------------------------------------
with tabs[5]:
    st.subheader("How much do the Moon, Sun and J2 matter?")
    st.write("Takes the **two-body-optimal** Hard NLP and PINN thrust and flies it through dynamics "
             "with each perturbation switched on, using the DE440s ephemeris for your departure date.")
    if not HAS_DATA:
        st.warning("Needs the DE440s CSVs in data/csv_output/de440s/.")
    else:
        if st.button("Run perturbation check", type="primary"):
            report_run(*run_script([PY, "perturbation_check.py", "--case", case, "--epoch", epoch,
                                    "--dpi", "150"])[::2], "Perturbation check")
        table = RESULTS / f"perturbation_table_{case}.csv"
        if table.exists():
            st.caption(f"{table.relative_to(ROOT)} · {fmt_time(table)}")
            st.dataframe(pd.read_csv(table), width="stretch", hide_index=True)
        show_figures(FIGS / case, ["perturbation_effect.png"])
        st.caption("To optimize *with* the perturbations, choose them in the sidebar and rerun the Hard "
                   "solvers and the Compare tab.")

# --------------------------------------------------------------------------
# 7. Results explorer
# --------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Browse every saved result")
    files = sorted(RESULTS.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("No results yet.")
    else:
        pick = st.selectbox("Result file", files, format_func=lambda p: f"{p.name} · {fmt_time(p)}")
        d = np.load(pick, allow_pickle=True)
        scalars = {k: d[k].item() for k in d.files if d[k].ndim == 0}
        arrays = {k: d[k].shape for k in d.files if d[k].ndim > 0}
        c1, c2 = st.columns([2, 1])
        with c1:
            if "t" in d.files and ("X" in d.files or "X_abs" in d.files):
                X = d["X"] if "X" in d.files else d["X_abs"]
                names = ["r [km]", "θ [rad]", "v_r [m/s]", "v_θ [m/s]", "mass [kg]"][: X.shape[0]]
                k = st.radio("Plot", names, horizontal=True)
                i = names.index(k)
                y = X[i] / 1e3 if i == 0 else X[i]
                fig = go.Figure(go.Scatter(x=d["t"] / DAY, y=y, line=dict(color=ui.RED)))
                fig.update_layout(height=380, xaxis_title="time [days]", yaxis_title=k,
                                  margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, key="explorer_plot")
        with c2:
            st.markdown("**Scalars**")
            st.dataframe(pd.DataFrame({"value": {k: str(v)[:60] for k, v in scalars.items()}}), width="stretch")
            st.markdown("**Arrays**")
            st.dataframe(pd.DataFrame({"shape": {k: str(v) for k, v in arrays.items()}}), width="stretch")
        csv_path = pick.with_suffix(".csv")
        if csv_path.exists():
            st.download_button("Download CSV", csv_path.read_bytes(), file_name=csv_path.name, mime="text/csv")
