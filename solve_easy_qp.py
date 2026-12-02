"""
solve_easy_qp.py
================
Exact convex baseline for the Easy Problem.

    minimize    sum_{k=0}^{N-1} (T_r,k^2 + T_theta,k^2)
    subject to  x_{k+1} = A x_k + B u_k          (linearized, discretized dynamics)
                x_0 = dx_init,  x_N = dx_target  (dtheta_N free unless fixed)
                -T_max <= T_r,k, T_theta,k <= T_max

Solved in canonical units with CVXPY (CLARABEL by default, or OSQP).
Results are converted back to SI and saved to results/easy_qp_<case>.npz and .csv
so the Easy PINN and the Hard PINN/NLP can be compared against this optimum.

As a sanity check, the optimal thrust profile is also flown through the full
nonlinear dynamics (with mass depletion) to show how far the linear model's
answer is from what the real spacecraft would do.

Usage
-----
    python solve_easy_qp.py                    # all scenarios
    python solve_easy_qp.py --case close_test
    python solve_easy_qp.py --case leo_geo --solver OSQP --method euler
    python solve_easy_qp.py --case leo_geo --tf-days 150 --N 3000
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.integrate import solve_ivp

import data_config as cfg

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_and_solve(sc: cfg.Scenario, method: str = "zoh", solver: str = "CLARABEL", verbose: bool = False):
    """Build the QP for scenario `sc` and solve it. Returns a dict of canonical arrays."""
    A, B = sc.matrices(method)
    N, nx, nu = sc.N, 4, 2
    x0, xN, mask = sc.x0(), sc.xN(), sc.terminal_mask()

    # Variable scaling for conditioning: X = Dx Z, U = T_max V, with Z, V ~ O(1).
    # This is a pure change of variables; the optimum is unchanged.
    sx = np.maximum(np.abs(x0), np.abs(np.nan_to_num(xN)))
    sx[1] = 1.0                                   # dtheta: radians are already O(1)
    sx = np.where(sx > 0, sx, 1.0)
    Dinv = np.diag(1.0 / sx)
    A_s = Dinv @ A @ np.diag(sx)
    B_s = Dinv @ B * cfg.T_MAX_C

    t_build = time.perf_counter()
    Z = cp.Variable((nx, N + 1))
    V = cp.Variable((nu, N))
    constraints = [
        Z[:, 0] == x0 / sx,
        Z[:, 1:] == A_s @ Z[:, :-1] + B_s @ V,
        cp.abs(V) <= 1.0,
        Z[mask, N] == xN[mask] / sx[mask],
    ]
    # sum V^2 = sum T^2 / T_max^2 : same minimizer as sum T^2.
    prob = cp.Problem(cp.Minimize(cp.sum_squares(V)), constraints)
    t_build = time.perf_counter() - t_build

    t_solve = time.perf_counter()
    solve_kwargs = {"solver": solver, "verbose": verbose}
    if solver == "OSQP":
        # OSQP's default infeasibility test gives false "infeasible" verdicts on
        # these long-horizon equality-constrained QPs; tighten it so it only
        # triggers on genuinely infeasible problems.
        solve_kwargs.update(eps_abs=1e-9, eps_rel=1e-9, max_iter=200_000, polish=True,
                            eps_prim_inf=1e-15, eps_dual_inf=1e-15)
    prob.solve(**solve_kwargs)
    t_solve = time.perf_counter() - t_solve

    out = {
        "status": prob.status,
        "solver": solver,
        "method": method,
        "build_time_s": t_build,
        "wall_time_s": t_solve,
        "solver_time_s": prob.solver_stats.solve_time,
        "iterations": prob.solver_stats.num_iters,
        "X": None if Z.value is None else sx[:, None] * np.asarray(Z.value),
        "U": None if V.value is None else cfg.T_MAX_C * np.asarray(V.value),
    }
    return out


def propagate_nonlinear(sc: cfg.Scenario, U: np.ndarray) -> np.ndarray:
    """Fly the zero-order-hold thrust profile U (canonical, 2 x N) through the
    nonlinear 5-state dynamics. Returns states at the N+1 grid points (5 x N+1)."""
    x = np.append(sc.initial_state_abs(), cfg.M0_C)
    traj = np.empty((5, sc.N + 1))
    traj[:, 0] = x
    for k in range(sc.N):
        u = U[:, k]
        sol = solve_ivp(
            lambda t, s: cfg.nonlinear_rhs(t, s, u),
            (0.0, sc.dt),
            x,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
        )
        x = sol.y[:, -1]
        traj[:, k + 1] = x
    return traj


def summarize(sc: cfg.Scenario, res: dict, nl: np.ndarray | None) -> dict:
    """Compute SI metrics and print a report."""
    U_si = cfg.to_si(res["U"], "force")                # N
    dt_si = float(cfg.to_si(sc.dt, "time"))           # s
    T_mag = np.hypot(U_si[0], U_si[1])

    metrics = {
        "objective_sum_T2_N2": float(np.sum(U_si**2)),
        "energy_integral_N2s": float(np.sum(U_si**2) * dt_si),
        "delta_v_m_s": float(np.sum(T_mag) / cfg.M0 * dt_si),
        "propellant_kg_est": float(np.sum(T_mag) * dt_si / (cfg.ISP * cfg.G0)),
        "peak_thrust_N": float(T_mag.max()),
        "saturated_fraction": float(np.mean(np.abs(U_si) >= 0.999 * cfg.T_MAX)),
    }

    # Linear-model terminal residual (should be ~solver tolerance)
    X = res["X"]
    mask = sc.terminal_mask()
    lin_err = np.abs(X[mask, -1] - sc.xN()[mask])
    metrics["linear_terminal_residual_canonical"] = float(lin_err.max())

    print(f"\n=== {sc.name}: status = {res['status']} ({res['solver']}, {res['method']}) ===")
    print(f"  build {res['build_time_s']*1e3:.1f} ms | solve wall {res['wall_time_s']*1e3:.1f} ms"
          f" | solver {1e3*(res['solver_time_s'] or 0):.1f} ms | iters {res['iterations']}")
    print(f"  optimal objective  sum T^2          = {metrics['objective_sum_T2_N2']:.6e} N^2")
    print(f"  energy integral    sum T^2 dt       = {metrics['energy_integral_N2s']:.6e} N^2 s")
    print(f"  delta-v (sum |T|/m0 dt)             = {metrics['delta_v_m_s']:,.2f} m/s")
    print(f"  propellant estimate                 = {metrics['propellant_kg_est']:.3f} kg")
    print(f"  peak |T| = {metrics['peak_thrust_N']:.4f} N, components at bound: "
          f"{100*metrics['saturated_fraction']:.1f}%")
    print(f"  linear-model terminal residual      = {metrics['linear_terminal_residual_canonical']:.2e} (canonical)")

    # Thrust profile preview
    idx = np.linspace(0, sc.N - 1, 8).astype(int)
    print("  thrust profile (sampled):")
    print("      k      t [day]     T_r [N]   T_theta [N]")
    for k in idx:
        print(f"  {k:5d}  {k*dt_si/cfg.DAY:10.3f}  {U_si[0,k]:+10.5f}  {U_si[1,k]:+10.5f}")

    if nl is not None:
        tgt = sc.target_state_abs()
        r_err = cfg.to_si(nl[0, -1] - tgt[0], "length")
        vr_err = cfg.to_si(nl[2, -1] - tgt[2], "velocity")
        vt_err = cfg.to_si(nl[3, -1] - tgt[3], "velocity")
        metrics.update(
            nonlinear_r_error_m=float(r_err),
            nonlinear_vr_error_m_s=float(vr_err),
            nonlinear_vtheta_error_m_s=float(vt_err),
            nonlinear_final_mass_kg=float(cfg.to_si(nl[4, -1], "mass")),
        )
        print("  nonlinear check (same thrust flown through the full dynamics):")
        print(f"      final r error       = {r_err/1e3:+,.3f} km  "
              f"(target r = {sc.r_target/1e3:,.1f} km)")
        print(f"      final v_r error     = {vr_err:+,.3f} m/s")
        print(f"      final v_theta error = {vt_err:+,.3f} m/s")
        print(f"      final mass          = {metrics['nonlinear_final_mass_kg']:.3f} kg")
    return metrics


def save(sc: cfg.Scenario, res: dict, metrics: dict, nl: np.ndarray | None):
    """Save SI arrays to results/easy_qp_<case>.npz and .csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    t = np.arange(sc.N + 1) * float(cfg.to_si(sc.dt, "time"))
    dX = cfg.state_to_si(res["X"])                               # [m, rad, m/s, m/s]
    ref = cfg.state_to_si(sc.reference_state())
    ref_traj = ref[:, None] + np.outer([0.0, 0.0, 0.0, 0.0], t)
    ref_traj[1] = cfg.to_si(sc.n, "angular_rate") * t            # reference theta = n t
    X_abs = ref_traj + dX                                        # absolute r, theta, v_r, v_theta
    U = cfg.to_si(res["U"], "force")

    base = RESULTS_DIR / f"easy_qp_{sc.name}"
    scenario_info = {f"scenario_{k}": v for k, v in dataclasses.asdict(sc).items() if v is not None}
    np.savez(
        base.with_suffix(".npz"),
        t=t,
        dX=dX,
        X_abs=X_abs,
        U=U,
        X_canonical=res["X"],
        U_canonical=res["U"],
        X_nonlinear=None if nl is None else nl,
        status=res["status"],
        solver=res["solver"],
        method=res["method"],
        solve_time_s=res["wall_time_s"],
        **metrics,
        **scenario_info,
    )

    # CSV: one row per grid point; control at k is held over [t_k, t_{k+1}),
    # so the last row has no control (NaN).
    U_pad = np.hstack([U, np.full((2, 1), np.nan)])
    cols = [t, dX[0], dX[1], dX[2], dX[3], X_abs[0], X_abs[1], X_abs[2], X_abs[3], U_pad[0], U_pad[1]]
    header = "t_s,dr_m,dtheta_rad,dv_r_m_s,dv_theta_m_s,r_m,theta_rad,v_r_m_s,v_theta_m_s,T_r_N,T_theta_N"
    np.savetxt(base.with_suffix(".csv"), np.column_stack(cols), delimiter=",", header=header, comments="")
    print(f"  saved {base.with_suffix('.npz').name} and {base.with_suffix('.csv').name} in results/")


def main():
    p = argparse.ArgumentParser(description="Solve the Easy (convex QP) LEO->GEO problem with CVXPY.")
    p.add_argument("--case", default="all", choices=["all", *cfg.SCENARIOS])
    p.add_argument("--solver", default="CLARABEL", choices=["CLARABEL", "OSQP"])
    p.add_argument("--method", default="zoh", choices=["zoh", "euler"])
    p.add_argument("--N", type=int, help="override number of steps")
    p.add_argument("--tf-days", type=float, help="override transfer time in days")
    p.add_argument("--no-nonlinear-check", action="store_true", help="skip nonlinear propagation")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    names = list(cfg.SCENARIOS) if args.case == "all" else [args.case]
    for name in names:
        sc = cfg.SCENARIOS[name]
        if args.N or args.tf_days:
            sc = dataclasses.replace(
                sc,
                N=args.N or sc.N,
                t_f=args.tf_days * cfg.DAY if args.tf_days else sc.t_f,
            )
        print("\n" + sc.summary())

        res = build_and_solve(sc, args.method, args.solver, args.verbose)
        if res["status"] not in ("optimal", "optimal_inaccurate"):
            print(f"  !! solver returned '{res['status']}'. If infeasible, the thrust bound "
                  f"cannot reach the target in t_f; try a larger --tf-days.")
            if args.method == "euler":
                print(f"     Note: forward Euler amplifies the orbital oscillation every step "
                      f"(n*dt = {sc.n*sc.dt:.3f} rad, {sc.N} steps), which can make long "
                      f"horizons numerically infeasible. Use --method zoh (exact).")
            continue

        nl = None if args.no_nonlinear_check else propagate_nonlinear(sc, res["U"])
        metrics = summarize(sc, res, nl)
        save(sc, res, metrics, nl)


if __name__ == "__main__":
    main()
