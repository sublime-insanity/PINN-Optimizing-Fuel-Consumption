"""
solve_hard_nlp.py
=================
Classical nonlinear benchmark for the Hard Problem: direct trapezoidal
collocation solved with scipy.optimize.minimize (SLSQP).

    minimize    m_0 - m_N                         (fuel used)
    subject to  x_{k+1} - x_k - h/2 (f(x_k,u_k) + f(x_{k+1},u_{k+1})) = 0
                x_0 = initial circular orbit, x_N = target circular orbit
                (theta_N free), T_r,k^2 + T_theta,k^2 <= T_max^2, m_k >= m_dry

States [r, theta, v_r, v_theta, m] and controls [T_r, T_theta] live at N+1
nodes (canonical units). Decision variables are scaled to O(1), and the
states are solved as deviations from the spiral guess, defects are measured
in units of the maximum thrust acceleration, and the objective, defect and
constraint Jacobians are analytic, so each SLSQP
iteration is cheap. The initial guess is the ramped spiral from
data_config (default), a straight-line interpolation, or the Easy QP result.

Usage
-----
    python solve_hard_nlp.py                       # leo_geo, N = 150
    python solve_hard_nlp.py --case close_test --N 120
    python solve_hard_nlp.py --init easy_qp --maxiter 300
    python solve_hard_nlp.py --pert full               # with J2 + Moon + Sun (DE440s)
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import data_config as cfg
from ephemeris import PERT_MODES, make_perturbations, result_suffix

RESULTS_DIR = Path(__file__).resolve().parent / "results"
EPS_THRUST = 1e-8


# --------------------------------------------------------------------------
# Dynamics and analytic Jacobians (vectorised over nodes)
# --------------------------------------------------------------------------
def rhs_jac(X, U, t=None, pert=None):
    """f(X, U) (5, K), df/dX (5, 5, K), df/dU (5, 2, K) in canonical units.

    pert: optional ephemeris.Perturbations, applied orbit-averaged (exact J2,
    Moon/Sun averaged over one revolution) at node times t.
    """
    r, th, vr, vt, m = X
    Tr, Tt = U
    c = cfg.C_EXHAUST_C
    s = np.sqrt(Tr**2 + Tt**2 + EPS_THRUST * cfg.T_MAX_C**2)
    K = X.shape[1]
    f = np.array([
        vr,
        vt / r,
        Tr / m + vt**2 / r - 1.0 / r**2,
        Tt / m - vr * vt / r,
        -s / c,
    ])
    Jx = np.zeros((5, 5, K))
    Jx[0, 2] = 1.0
    Jx[1, 0] = -vt / r**2
    Jx[1, 3] = 1.0 / r
    Jx[2, 0] = -vt**2 / r**2 + 2.0 / r**3
    Jx[2, 3] = 2.0 * vt / r
    Jx[2, 4] = -Tr / m**2
    Jx[3, 0] = vr * vt / r**2
    Jx[3, 2] = -vt / r
    Jx[3, 3] = -vr / r
    Jx[3, 4] = -Tt / m**2
    Ju = np.zeros((5, 2, K))
    Ju[2, 0] = 1.0 / m
    Ju[3, 1] = 1.0 / m
    Ju[4, 0] = -Tr / (s * c)
    Ju[4, 1] = -Tt / (s * c)
    if pert is not None:
        a_r, a_t, dar_dr, dat_dr = pert.averaged_with_dr(t, r)
        f[2] += a_r
        f[3] += a_t
        Jx[2, 0] += dar_dr
        Jx[3, 0] += dat_dr
    return f, Jx, Ju


class Collocation:
    """Trapezoidal transcription with variable scaling X = sx * Zx, U = T_max * Zu."""

    def __init__(self, sc: cfg.Scenario, N: int, pert=None):
        self.sc, self.N, self.K = sc, N, N + 1
        self.h = sc.tf_c / N
        self.pert = pert
        j2 = bool(pert is not None and pert.j2)
        self.t_nodes = np.linspace(0.0, sc.tf_c, self.K)
        tau = np.linspace(0.0, 1.0, self.K)
        self.Xref, _ = sc.spiral_guess(tau, j2)             # offset: spiral guess at nodes
        Xg, _ = sc.spiral_guess(np.linspace(0, 1, 2001))
        dr = abs(Xg[0, -1] - Xg[0, 0])
        dv = abs(Xg[3, -1] - Xg[3, 0])
        self.fuel_scale = max(1.0 - Xg[4, -1], 1e-4)
        # Deviation scales: X = Xref + sx * Zx, so Zx ~ O(1) means "1% of the transfer"
        self.sx = np.array([
            1e-2 * dr,
            1e-2 * max(abs(Xg[1, -1]), 1.0),
            max(np.abs(Xg[2]).max(), 1e-6),
            1e-2 * dv,
            1e-2 * self.fuel_scale,
        ])
        self.su = cfg.T_MAX_C
        # Defect row scales: change of each state over one step at max thrust
        self.ds = self.h * np.array([
            max(np.abs(Xg[2]).max(), 1e-6),
            max(abs(Xg[1, -1]), 1.0) / sc.tf_c,
            cfg.T_MAX_C,
            cfg.T_MAX_C,
            cfg.T_MAX_C / cfg.C_EXHAUST_C,
        ])
        self.nz = 7 * self.K
        self.x_start = np.append(sc.initial_state_abs(j2), cfg.M0_C)
        self.x_target = sc.target_state_abs(j2)
        self.tmask = sc.terminal_mask()

        # Index helpers into z
        K = self.K
        self.ix = np.arange(5 * K).reshape(5, K)
        self.iu = 5 * K + np.arange(2 * K).reshape(2, K)

    # ---- packing ----
    def pack(self, X, U):
        return np.concatenate([((X - self.Xref) / self.sx[:, None]).ravel(), (U / self.su).ravel()])

    def unpack(self, z):
        K = self.K
        X = self.Xref + z[: 5 * K].reshape(5, K) * self.sx[:, None]
        U = z[5 * K:].reshape(2, K) * self.su
        return X, U

    # ---- objective: fuel / fuel_scale ----
    def obj(self, z):
        X, _ = self.unpack(z)
        return (X[4, 0] - X[4, -1]) / self.fuel_scale

    def obj_grad(self, z):
        g = np.zeros(self.nz)
        g[self.ix[4, 0]] = self.sx[4] / self.fuel_scale
        g[self.ix[4, -1]] = -self.sx[4] / self.fuel_scale
        return g

    # ---- equality: defects + boundary conditions ----
    def eq(self, z):
        X, U = self.unpack(z)
        f, _, _ = rhs_jac(X, U, self.t_nodes, self.pert)
        D = X[:, 1:] - X[:, :-1] - 0.5 * self.h * (f[:, 1:] + f[:, :-1])
        D /= self.ds[:, None]
        bc0 = (X[:, 0] - self.x_start) / self.sx
        bcN = ((X[:4, -1] - np.nan_to_num(self.x_target)) / self.sx[:4])[self.tmask]
        return np.concatenate([D.ravel(), bc0, bcN])

    def eq_jac(self, z):
        X, U = self.unpack(z)
        _, Jx, Ju = rhs_jac(X, U, self.t_nodes, self.pert)
        N, K, h, sx, su, ds = self.N, self.K, self.h, self.sx, self.su, self.ds
        n_bcN = int(self.tmask.sum())
        J = np.zeros((5 * N + 5 + n_bcN, self.nz))
        k = np.arange(N)
        for i in range(5):
            rows = i * N + k
            for j in range(5):
                a = -0.5 * h * Jx[i, j, :-1] * sx[j] / ds[i]       # wrt x_k
                b = -0.5 * h * Jx[i, j, 1:] * sx[j] / ds[i]        # wrt x_{k+1}
                if i == j:
                    a = a - sx[j] / ds[i]
                    b = b + sx[j] / ds[i]
                J[rows, self.ix[j, :-1]] += a
                J[rows, self.ix[j, 1:]] += b
            for j in range(2):
                J[rows, self.iu[j, :-1]] += -0.5 * h * Ju[i, j, :-1] * su / ds[i]
                J[rows, self.iu[j, 1:]] += -0.5 * h * Ju[i, j, 1:] * su / ds[i]
        row = 5 * N
        for i in range(5):
            J[row + i, self.ix[i, 0]] = 1.0
        row += 5
        for i in np.flatnonzero(self.tmask):
            J[row, self.ix[i, -1]] = 1.0
            row += 1
        return J

    # ---- inequality: 1 - (T_r^2 + T_theta^2)/T_max^2 >= 0 ----
    def ineq(self, z):
        K = self.K
        Zu = z[5 * K:].reshape(2, K)
        return 1.0 - Zu[0] ** 2 - Zu[1] ** 2

    def ineq_jac(self, z):
        K = self.K
        Zu = z[5 * K:].reshape(2, K)
        J = np.zeros((K, self.nz))
        J[np.arange(K), self.iu[0]] = -2.0 * Zu[0]
        J[np.arange(K), self.iu[1]] = -2.0 * Zu[1]
        return J

    def bounds(self):
        sx, ref = self.sx, self.Xref
        lo = np.full(self.nz, -np.inf)
        hi = np.full(self.nz, np.inf)
        lo[self.ix[0]] = (1.0 - ref[0]) / sx[0]                # above Earth's surface
        lo[self.ix[3]] = (0.0 - ref[3]) / sx[3]                # prograde
        lo[self.ix[4]] = (cfg.M_DRY_C - ref[4]) / sx[4]        # m >= m_dry
        hi[self.ix[4]] = (cfg.M0_C - ref[4]) / sx[4]
        lo[self.iu.ravel()] = -1.0
        hi[self.iu.ravel()] = 1.0
        return list(zip(lo, hi))

    def max_defect(self, z):
        """Max |defect| per state, in canonical units (unscaled)."""
        X, U = self.unpack(z)
        f, _, _ = rhs_jac(X, U, self.t_nodes, self.pert)
        D = X[:, 1:] - X[:, :-1] - 0.5 * self.h * (f[:, 1:] + f[:, :-1])
        return np.abs(D).max(axis=1)


def initial_guess(sc: cfg.Scenario, N: int, kind: str, j2: bool = False):
    tau = np.linspace(0.0, 1.0, N + 1)
    Xs, Us = sc.spiral_guess(tau, j2)
    if kind == "spiral":
        return Xs, Us
    if kind == "linear":
        x0 = np.append(sc.initial_state_abs(j2), cfg.M0_C)
        xN = np.append(sc.target_state_abs(j2), Xs[4, -1])
        xN[1] = Xs[1, -1]
        X = x0[:, None] + (xN - x0)[:, None] * tau
        return X, Us
    if kind == "easy_qp":
        path = RESULTS_DIR / f"easy_qp_{sc.name}.npz"
        if not path.exists():
            print(f"  {path.name} not found, falling back to the spiral guess")
            return Xs, Us
        d = np.load(path)
        tq = d["t"] / d["t"][-1]
        Xa = d["X_abs"]
        X = np.vstack([
            np.interp(tau, tq, cfg.to_canonical(Xa[0], "length")),
            np.interp(tau, tq, Xa[1]),
            np.interp(tau, tq, cfg.to_canonical(Xa[2], "velocity")),
            np.interp(tau, tq, cfg.to_canonical(Xa[3], "velocity")),
            Xs[4],
        ])
        Uq = cfg.to_canonical(d["U"], "force")
        tu = tq[:-1]
        U = np.vstack([np.interp(tau, tu, Uq[0]), np.interp(tau, tu, Uq[1])])
        return X, U
    raise ValueError(kind)


def main():
    p = argparse.ArgumentParser(description="Hard Problem: trapezoidal collocation + SLSQP.")
    p.add_argument("--case", default="leo_geo", choices=list(cfg.SCENARIOS))
    p.add_argument("--N", type=int, default=150, help="number of collocation intervals")
    p.add_argument("--tf-days", type=float, help="override transfer time")
    p.add_argument("--init", default="spiral", choices=["spiral", "linear", "easy_qp"])
    p.add_argument("--pert", default="none", choices=list(PERT_MODES),
                   help="perturbations in the dynamics: none (two-body), j2, full (J2 + Moon + Sun)")
    p.add_argument("--epoch", help="departure epoch, UTC ISO format (default: scenario epoch_utc)")
    p.add_argument("--maxiter", type=int, default=500)
    p.add_argument("--ftol", type=float, default=1e-7,
                   help="SLSQP stopping tolerance on the (O(1)-scaled) fuel objective")
    args = p.parse_args()

    sc = cfg.SCENARIOS[args.case]
    if args.tf_days:
        sc = dataclasses.replace(sc, t_f=args.tf_days * cfg.DAY)
    if args.epoch:
        sc = dataclasses.replace(sc, epoch_utc=args.epoch)
    print(sc.summary())
    pert = make_perturbations(sc, args.pert)
    j2 = bool(pert is not None and pert.j2)
    if pert is not None:
        print(f"  perturbations: {pert.label()} (Moon/Sun orbit-averaged), epoch {sc.epoch_utc} UTC")
    prob = Collocation(sc, args.N, pert)
    X0, U0 = initial_guess(sc, args.N, args.init, j2)
    U0 = np.clip(U0, -0.99 * cfg.T_MAX_C, 0.99 * cfg.T_MAX_C)
    z0 = prob.pack(X0, U0)
    print(f"  SLSQP: N = {args.N} intervals, {prob.nz} variables, "
          f"{len(prob.eq(z0))} equalities, {prob.K} thrust-norm inequalities, init = {args.init}")
    print(f"  initial guess: fuel {prob.obj(z0)*prob.fuel_scale*cfg.M0:.3f} kg, "
          f"max scaled defect {np.abs(prob.eq(z0)).max():.2e}")

    t0 = time.perf_counter()
    res = minimize(
        prob.obj, z0, jac=prob.obj_grad, method="SLSQP", bounds=prob.bounds(),
        constraints=[
            {"type": "eq", "fun": prob.eq, "jac": prob.eq_jac},
            {"type": "ineq", "fun": prob.ineq, "jac": prob.ineq_jac},
        ],
        options={"maxiter": args.maxiter, "ftol": args.ftol, "disp": False},
    )
    runtime = time.perf_counter() - t0

    X, U = prob.unpack(res.x)
    tgt = sc.target_state_abs(j2)
    r_err = float(cfg.to_si(X[0, -1] - tgt[0], "length"))
    vr_err = float(cfg.to_si(X[2, -1] - tgt[2], "velocity"))
    vt_err = float(cfg.to_si(X[3, -1] - tgt[3], "velocity"))
    fuel_kg = float(cfg.to_si(X[4, 0] - X[4, -1], "mass"))
    max_def = prob.max_defect(res.x)
    max_scaled_eq = float(np.abs(prob.eq(res.x)).max())

    print(f"\n=== Hard NLP ({sc.name}): success = {res.success}, status {res.status}: {res.message} ===")
    print(f"  iterations {res.nit}, function evals {res.nfev}, runtime {runtime:.2f} s")
    print(f"  fuel used           = {fuel_kg:.3f} kg  (final mass {cfg.to_si(X[4,-1],'mass'):.3f} kg)")
    print(f"  delta-v (rocket eq) = {cfg.ISP*cfg.G0*np.log(X[4,0]/X[4,-1]):,.1f} m/s")
    print(f"  final-state error   : r {r_err/1e3:+.4f} km, v_r {vr_err:+.4f} m/s, v_t {vt_err:+.4f} m/s")
    print(f"  max |T| = {cfg.to_si(np.hypot(*U).max(),'force'):.4f} N, final theta = {X[1,-1]/(2*np.pi):.1f} revs")
    print(f"  max scaled constraint violation = {max_scaled_eq:.2e}")
    print("  max trapezoid defect (canonical) [r, theta, v_r, v_theta, m] = "
          + ", ".join(f"{v:.2e}" for v in max_def))

    t = np.linspace(0.0, sc.t_f, args.N + 1)
    X_si = np.vstack([cfg.to_si(X[0], "length"), X[1], cfg.to_si(X[2], "velocity"),
                      cfg.to_si(X[3], "velocity"), cfg.to_si(X[4], "mass")])
    U_si = cfg.to_si(U, "force")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"hard_nlp_{sc.name}{result_suffix(args.pert)}.npz"
    np.savez(
        out, t=t, X=X_si, U=U_si, mass=X_si[4], X_canonical=X, U_canonical=U,
        success=res.success, status=res.status, message=str(res.message), nit=res.nit,
        fuel_kg=fuel_kg, final_r_error_m=r_err, final_vr_error_m_s=vr_err, final_vtheta_error_m_s=vt_err,
        max_defect_canonical=max_def, max_scaled_constraint=max_scaled_eq,
        solve_time_s=runtime, scenario=sc.name, t_f=sc.t_f, N=args.N, init=args.init,
        pert=args.pert, epoch_utc=sc.epoch_utc,
    )
    print(f"  saved {out.name} in results/")


if __name__ == "__main__":
    main()
