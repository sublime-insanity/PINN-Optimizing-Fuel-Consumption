"""
evaluate_and_plot.py
====================
Validation and report figures for the Easy QP, Hard PINN and Hard NLP solutions.

For each available result in results/ (easy_qp_<case>.npz, hard_pinn_<case>.npz,
hard_nlp_<case>.npz) this script:

1. Rolls the solver's thrust profile out through the true nonlinear 5-state
   dynamics with scipy.integrate.solve_ivp (RK45 by default). The Easy QP thrust
   is held constant over each step (zero-order hold, as designed); PINN and NLP
   thrust is linearly interpolated between their output nodes. This shows how
   far each "optimal" control actually lands from the target orbit.
2. Writes figures to figures/<case>/:
     trajectory_2d.png      x-y trajectories with Earth and both orbits
     controls_and_mass.png  T_r, T_theta, |T|, mass, r and v_theta vs time
     pinn_convergence.png   PINN loss components (log scale)
3. Prints and saves results/comparison_table_<case>.csv.

Usage
-----
    python evaluate_and_plot.py                    # leo_geo
    python evaluate_and_plot.py --case close_test
    python evaluate_and_plot.py --rk-method DOP853 --rtol 1e-10
    python evaluate_and_plot.py --pert full     # results from --pert full, judged with J2 + Moon + Sun
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

import data_config as cfg  # noqa: E402
from ephemeris import PERT_MODES, make_perturbations, result_suffix  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIG_ROOT = ROOT / "figures"

STYLE = {
    "Easy QP (linear model)": dict(color="0.45", ls="--"),
    "Easy QP": dict(color="#d62728", ls="-"),
    "Hard PINN": dict(color="#1f77b4", ls="-"),
    "Hard NLP": dict(color="#2ca02c", ls="-"),
}

plt.rcParams.update({
    "font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight", "legend.frameon": False,
})


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_methods(case: str, suffix: str = "") -> dict:
    """Return {name: dict(t, X (5,K) SI, tu, U (2,·) SI, mode, solve_time, raw)}."""
    out = {}
    p = RESULTS_DIR / f"easy_qp_{case}.npz"
    if p.exists():
        d = np.load(p)
        X = np.vstack([d["X_abs"], np.full(d["t"].size, cfg.M0)])   # mass fixed in the linear model
        out["Easy QP"] = dict(t=d["t"], X=X, tu=d["t"], U=d["U"], mode="zoh",
                              solve_time=float(d["solve_time_s"]), raw=d)
    p = RESULTS_DIR / f"hard_pinn_{case}{suffix}.npz"
    if p.exists():
        d = np.load(p)
        out["Hard PINN"] = dict(t=d["t"], X=d["X"], tu=d["t"], U=d["U"], mode="linear",
                                solve_time=float(d["solve_time_s"]), raw=d)
    p = RESULTS_DIR / f"hard_nlp_{case}{suffix}.npz"
    if p.exists():
        d = np.load(p)
        out["Hard NLP"] = dict(t=d["t"], X=d["X"], tu=d["t"], U=d["U"], mode="linear",
                               solve_time=float(d["solve_time_s"]), raw=d)
    for name in ("Easy QP", "Hard PINN", "Hard NLP"):
        if name not in out:
            print(f"  (no {name} result for '{case}', skipping it)")
    return out


def si_to_can(X):
    return np.vstack([cfg.to_canonical(X[0], "length"), X[1], cfg.to_canonical(X[2], "velocity"),
                      cfg.to_canonical(X[3], "velocity"), cfg.to_canonical(X[4], "mass")])


def can_to_si(X):
    return np.vstack([cfg.to_si(X[0], "length"), X[1], cfg.to_si(X[2], "velocity"),
                      cfg.to_si(X[3], "velocity"), cfg.to_si(X[4], "mass")])


# --------------------------------------------------------------------------
# True nonlinear rollout
# --------------------------------------------------------------------------
def rollout(sc, tu_si, U_si, mode, method, rtol, n_plot, pert=None):
    """Integrate the nonlinear 5-state ODE under the given thrust profile.

    mode 'zoh'   : U[:, k] held constant on [tu_k, tu_{k+1})   (U has len(tu)-1 columns)
    mode 'linear': U linearly interpolated between nodes tu    (U has len(tu) columns)
    pert: optional ephemeris.Perturbations (full, not averaged); with J2 the
    rollout starts at the J2-corrected circular speed.
    Returns (t_dense [s], X_dense SI (5, n)), integrating segment by segment so
    the solver never steps across a control kink.
    """
    tu = cfg.to_canonical(tu_si, "time")
    U = cfg.to_canonical(U_si, "force")
    # start on the true circular orbit of the dynamics being integrated
    x = np.append(sc.initial_state_abs(bool(pert is not None and pert.j2)), cfg.M0_C)
    t_plot = np.linspace(0.0, tu[-1], n_plot)
    ts, xs = [np.array([0.0])], [x[:, None]]
    for k in range(len(tu) - 1):
        t0, t1 = tu[k], tu[k + 1]
        if mode == "zoh":
            u0 = u1 = U[:, k]
        else:
            u0, u1 = U[:, k], U[:, k + 1]

        def f(t, s, t0=t0, t1=t1, u0=u0, u1=u1):
            w = (t - t0) / (t1 - t0)
            return cfg.nonlinear_rhs(t, s, (1 - w) * u0 + w * u1, pert=pert)

        te = t_plot[(t_plot > t0) & (t_plot < t1)]
        te = np.append(te, t1)
        sol = solve_ivp(f, (t0, t1), x, method=method, rtol=rtol, atol=rtol * 1e-3, t_eval=te)
        x = sol.y[:, -1]
        ts.append(sol.t)
        xs.append(sol.y)
    return cfg.to_si(np.concatenate(ts), "time"), can_to_si(np.hstack(xs))


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def node_controls(m):
    """Controls at the state nodes (ZOH: repeat last value)."""
    if m["mode"] == "zoh":
        return np.hstack([m["U"], m["U"][:, -1:]])
    return m["U"]


def control_energy(m):
    """int ||T||^2 dt  [N^2 s]."""
    T2 = np.sum(m["U"] ** 2, axis=0)
    if m["mode"] == "zoh":
        return float(np.sum(T2 * np.diff(m["tu"])))
    return float(np.trapezoid(T2, m["tu"]))


def max_dynamics_residual(m, pert=None):
    """Max trapezoidal residual of the v_r and v_theta equations along the
    solver's own trajectory, in mm/s^2 (compare: T_max/m0 = 1 mm/s^2)."""
    X = si_to_can(m["X"])
    t = cfg.to_canonical(m["t"], "time")
    if m["mode"] == "zoh":
        Ua = cfg.to_canonical(m["U"], "force")
        Ub = Ua
    else:
        Uc = cfg.to_canonical(m["U"], "force")
        Ua, Ub = Uc[:, :-1], Uc[:, 1:]
    fa = np.array([cfg.nonlinear_rhs(t[k], X[:, k], Ua[:, k], pert=pert) for k in range(X.shape[1] - 1)]).T
    fb = np.array([cfg.nonlinear_rhs(t[k + 1], X[:, k + 1], Ub[:, k], pert=pert) for k in range(X.shape[1] - 1)]).T
    dXdt = np.diff(X, axis=1) / np.diff(t)
    res = np.abs(dXdt - 0.5 * (fa + fb))[2:4]
    return float(cfg.to_si(res.max(), "acceleration") * 1e3)


def orbit_errors(sc, x_final_si, j2: bool = False):
    """(radius error km, velocity error m/s) of a final SI state vs the target
    circular orbit (J2-corrected circular speed when j2=True)."""
    r_t = sc.r_target
    v_t = float(cfg.to_si(cfg.circular_speed(cfg.to_canonical(r_t, "length"), j2), "velocity"))
    dr = (x_final_si[0] - r_t) / 1e3
    dv = float(np.hypot(x_final_si[2], x_final_si[3] - v_t))
    return float(dr), dv


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def densify_polar(t, r, th, n=200_000):
    """Interpolate a polar trajectory onto a fine time grid (for smooth x-y curves)."""
    tf = np.linspace(t[0], t[-1], n)
    return np.interp(tf, t, r), np.interp(tf, t, th)


def draw_frame(ax, sc):
    s = 1e-3 / 1e3                                   # m -> 1000 km
    ax.add_patch(plt.Circle((0, 0), cfg.R_EARTH * s, color="#9ecae1", zorder=0))
    phi = np.linspace(0, 2 * np.pi, 400)
    for rad, lab, st in ((sc.r_init, "initial orbit", ":"), (sc.r_target, "target orbit", "--")):
        ax.plot(rad * s * np.cos(phi), rad * s * np.sin(phi), color="k", lw=0.8, ls=st, label=lab)
    lim = 1.12 * max(sc.r_init, sc.r_target) * s
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x [1000 km]")
    ax.set_ylabel("y [1000 km]")


def plot_xy(ax, r, th, label, n_dense=200_000, t=None, **kw):
    s = 1e-6
    if t is not None:
        r, th = densify_polar(t, r, th, n_dense)
    ax.plot(r * s * np.cos(th), r * s * np.sin(th), lw=0.35, label=label, **kw)


def fig_trajectory(sc, methods, rolls, path, dpi):
    panels = [n for n in ("Easy QP", "Hard PINN", "Hard NLP") if n in methods]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.2), squeeze=False)
    for ax, name in zip(axes[0], panels):
        m = methods[name]
        draw_frame(ax, sc)
        if name == "Easy QP":
            plot_xy(ax, m["X"][0], m["X"][1], "linear-model trajectory", t=m["t"],
                    **STYLE["Easy QP (linear model)"])
        else:
            plot_xy(ax, m["X"][0], m["X"][1], "solver trajectory", t=m["t"], **STYLE[name])
        tr, Xr = rolls[name]
        plot_xy(ax, Xr[0], Xr[1], "true nonlinear rollout", color="#ff7f0e", ls="-", alpha=0.8)
        rf = Xr[0, -1] * 1e-6
        ax.plot(rf * np.cos(Xr[1, -1]), rf * np.sin(Xr[1, -1]), "o", color="#ff7f0e", ms=5)
        ax.set_title(name)
        leg = ax.legend(loc="upper right", fontsize=8)
        for line in leg.get_lines():
            line.set_linewidth(1.5)
    fig.suptitle(f"{sc.description}  ({sc.t_f/cfg.DAY:g} days)", y=1.02)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_controls(sc, methods, rolls, path, dpi):
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    ax = ax.ravel()
    day = cfg.DAY
    for name, m in methods.items():
        st = STYLE[name]
        tu = m["tu"] / day
        Un = node_controls(m)
        if m["mode"] == "zoh":
            kw = dict(where="post", lw=0.9, **st)
            ax[0].step(tu, Un[0], **kw)
            ax[1].step(tu, Un[1], **kw)
            ax[2].step(tu, np.hypot(*Un), label=name, **kw)
        else:
            ax[0].plot(tu, Un[0], lw=1.1, **st)
            ax[1].plot(tu, Un[1], lw=1.1, **st)
            ax[2].plot(tu, np.hypot(*Un), lw=1.1, label=name, **st)
        # mass: Easy QP's linear model has none, so show the rollout mass
        if name == "Easy QP":
            tr, Xr = rolls[name]
            ax[3].plot(tr / day, Xr[4], lw=1.1, label="Easy QP (rollout)", **st)
        else:
            ax[3].plot(m["t"] / day, m["X"][4], lw=1.1, label=name, **st)
        ax[4].plot(m["t"] / day, m["X"][0] / 1e3, lw=1.1, **st)
        ax[5].plot(m["t"] / day, m["X"][3] / 1e3, lw=1.1, **st)
    if "Easy QP" in rolls:
        tr, Xr = rolls["Easy QP"]
        ax[4].plot(tr / day, Xr[0] / 1e3, color="#ff7f0e", lw=0.6, alpha=0.8, label="Easy QP rollout")
        ax[5].plot(tr / day, Xr[3] / 1e3, color="#ff7f0e", lw=0.6, alpha=0.8)
    ax[2].axhline(cfg.T_MAX, color="k", ls=":", lw=1, label=r"$T_{max}$")
    ax[4].axhline(sc.r_target / 1e3, color="k", ls=":", lw=0.8)
    ax[5].axhline(np.sqrt(cfg.MU_EARTH / sc.r_target) / 1e3, color="k", ls=":", lw=0.8)
    labels = [r"$T_r$ [N]", r"$T_\theta$ [N]", r"$\|T\|$ [N]", "mass [kg]", "r [km]", r"$v_\theta$ [km/s]"]
    for a, lab in zip(ax, labels):
        a.set_ylabel(lab)
    for a in ax[4:]:
        a.set_xlabel("time [days]")
    ax[2].legend(fontsize=8)
    ax[3].legend(fontsize=8)
    ax[4].legend(fontsize=8)
    fig.suptitle(f"Controls and states: {sc.description}")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_pinn(d, path, dpi):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    it = np.arange(len(d["loss_total"]))
    n_adam = int(np.sum(d["loss_phase"] == 0))
    for a, key, title in zip(ax.ravel(), ("loss_total", "loss_ode", "loss_bc", "loss_fuel"),
                             ("Total loss", r"ODE residual $\mathcal{L}_{ODE}$",
                              r"Boundary loss $\mathcal{L}_{BC}$", "Fuel cost (m0 - mf)/m0")):
        y = np.abs(d[key])
        y = np.where(y > 0, y, np.nan)
        a.semilogy(it, y, lw=0.8, color="#1f77b4")
        lo = np.nanpercentile(y, 1)                  # ignore exact-start values like 1e-31
        a.set_ylim(bottom=max(lo / 3, np.nanmin(y)))
        if n_adam < len(it):
            a.axvline(n_adam, color="k", ls=":", lw=0.8)
            a.text(n_adam, a.get_ylim()[1], " L-BFGS", va="top", fontsize=8)
        a.set_title(title)
    for a in ax[1]:
        a.set_xlabel("iteration (Adam steps, then L-BFGS rounds of 20)")
    fig.suptitle("Hard PINN training convergence")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Validate solutions and make report figures.")
    p.add_argument("--case", default="leo_geo", choices=list(cfg.SCENARIOS))
    p.add_argument("--rk-method", default="RK45", help="solve_ivp method for the rollout")
    p.add_argument("--rtol", type=float, default=1e-9)
    p.add_argument("--n-plot", type=int, default=100_000, help="rollout output points")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--pert", default="none", choices=list(PERT_MODES),
                   help="evaluate the Hard results solved with this perturbation mode, and use "
                        "the same (un-averaged) perturbations as the true dynamics")
    p.add_argument("--epoch", help="departure epoch, UTC ISO format (default: from the results)")
    args = p.parse_args()

    import dataclasses
    sc = cfg.SCENARIOS[args.case]
    suffix = result_suffix(args.pert)
    tag = f"{args.case}{suffix}"
    print(sc.summary())
    methods = load_methods(args.case, suffix)
    if args.pert != "none":
        epochs = {str(m["raw"]["epoch_utc"]) for k, m in methods.items() if k != "Easy QP"}
        sc = dataclasses.replace(sc, epoch_utc=args.epoch or (epochs.pop() if len(epochs) == 1 else sc.epoch_utc))
    pert = make_perturbations(sc, args.pert)
    j2 = bool(pert is not None and pert.j2)
    if pert is not None:
        print(f"  true dynamics include {pert.label()} (full, not averaged), epoch {sc.epoch_utc} UTC")
    if not methods:
        print("No results found. Run solve_easy_qp.py / solve_hard_pinn.py / solve_hard_nlp.py first.")
        return
    t_f_saved = max(float(m["t"][-1]) for m in methods.values())
    if abs(t_f_saved - sc.t_f) > 1.0:
        sc = dataclasses.replace(sc, t_f=t_f_saved)
        print(f"  (results use t_f = {t_f_saved/cfg.DAY:g} days)")

    rolls, rows = {}, []
    for name, m in methods.items():
        print(f"  rolling out {name} through the nonlinear dynamics ({args.rk_method}) ...", flush=True)
        rolls[name] = rollout(sc, m["tu"], m["U"], m["mode"], args.rk_method, args.rtol, args.n_plot,
                              pert=pert)
        tr, Xr = rolls[name]
        sol_dr, sol_dv = orbit_errors(sc, m["X"][:, -1], j2)
        roll_dr, roll_dv = orbit_errors(sc, Xr[:, -1], j2)
        fuel = (Xr[4, 0] - Xr[4, -1]) if name == "Easy QP" else (m["X"][4, 0] - m["X"][4, -1])
        rows.append({
            "Method": name,
            "Fuel consumed (kg)": fuel,
            "Rollout fuel (kg)": Xr[4, 0] - Xr[4, -1],
            "Control energy int|T|^2 dt (N^2 s)": control_energy(m),
            "Final radius error, solution (km)": sol_dr,
            "Final velocity error, solution (m/s)": sol_dv,
            "Final radius error, true rollout (km)": roll_dr,
            "Final velocity error, true rollout (m/s)": roll_dv,
            "Max dynamics residual (mm/s^2)": max_dynamics_residual(m, pert),
            "Solve time (s)": m["solve_time"],
        })

    # ---- table ----
    RESULTS_DIR.mkdir(exist_ok=True)
    table = RESULTS_DIR / f"comparison_table_{tag}.csv"
    with open(table, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"\n=== Comparison ({tag}) ===")
    keys = list(rows[0])[1:]
    width = max(len(k) for k in keys)
    print(" " * width + "".join(f"{r['Method']:>14}" for r in rows))
    for k in keys:
        print(f"{k:<{width}}" + "".join(f"{r[k]:>14.4g}" for r in rows))
    print("\nNotes: Easy QP fuel is from flying its thrust through the nonlinear model "
          "(the linear model holds mass fixed).\n       Max dynamics residual is the trapezoidal "
          "v_r/v_theta residual on each solver's own trajectory; T_max/m0 = 1 mm/s^2.")
    if "Hard PINN" in methods:
        mr = methods["Hard PINN"]["raw"]["max_ode_residual_normalised"]
        print("       PINN autograd residual (units of each equation's scale) [r, th, v_r, v_t, m]: "
              + ", ".join(f"{v:.2e}" for v in mr))

    # ---- figures ----
    fig_dir = FIG_ROOT / tag
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_trajectory(sc, methods, rolls, fig_dir / "trajectory_2d.png", args.dpi)
    fig_controls(sc, methods, rolls, fig_dir / "controls_and_mass.png", args.dpi)
    if "Hard PINN" in methods:
        fig_pinn(methods["Hard PINN"]["raw"], fig_dir / "pinn_convergence.png", args.dpi)
    print(f"\n  saved {table.relative_to(ROOT)} and figures in {fig_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
