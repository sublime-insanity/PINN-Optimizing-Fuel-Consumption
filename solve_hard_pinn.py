"""
solve_hard_pinn.py
==================
Physics-informed neural network for the Hard Problem: continuous-time,
nonlinear, fuel-optimal LEO -> GEO transfer.

    minimize   (m(0) - m(t_f)) / m(0)
    subject to the 5 polar equations of motion (data_config.nonlinear_rhs),
               x(0) = circular initial orbit, x(t_f) = circular target orbit
               (theta(t_f) free), ||T|| <= T_max, m >= m_dry.

An MLP maps normalised time tau = t / t_f in [0, 1] to the 5 states and
2 controls. Everything is in canonical units (R_E = mu = m0 = 1) and float64.

Output parameterisation (the network learns corrections z to an analytic
quasi-circular spiral, see Scenario.spiral_guess):
    r       = r_guess * exp(z_r)                         > 0
    theta   = theta_guess + theta_scale * z_theta
    v_r     = v_r_guess + v_r_scale * z_vr
    v_theta = v_theta_guess * exp(z_vt)                  > 0 (prograde)
    m       = m_dry + (m_guess - m_dry) * exp(z_m)       > m_dry
    (T_r, T_theta) = T_max * tanh(rho) * (a, b) / rho,   rho = ||(a, b)||
                     -> ||T|| < T_max strictly
The network's last layer starts near zero, so training begins at the spiral.

Loss:
    L = w_fuel * fuel + w_phys * L_ODE + w_BC * L_BC
L_ODE is the mean squared ODE residual at M collocation points, using
torch.autograd.grad with d/dt = (1/t_f) d/dtau. Each residual is divided by a
characteristic rate, so velocity residuals are measured in units of the
maximum thrust acceleration T_max/m0. L_BC is normalised by the size of the
transfer. The fuel weight ramps up from 0 so the network first fits the physics.

Usage
-----
    python solve_hard_pinn.py                         # leo_geo, defaults
    python solve_hard_pinn.py --case close_test
    python solve_hard_pinn.py --adam-steps 4000 --lbfgs-iters 200 --width 64
    python solve_hard_pinn.py --pert full             # J2 + Moon + Sun (DE440s) in the physics
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import data_config as cfg
from ephemeris import PERT_MODES, make_perturbations, result_suffix

torch.set_default_dtype(torch.float64)
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EPS_THRUST = 1e-8   # smoothing inside sqrt(T_r^2 + T_theta^2 + eps), per spec


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
class HardPINN(nn.Module):
    def __init__(self, sc: cfg.Scenario, width: int = 128, depth: int = 4, j2: bool = False):
        super().__init__()
        self.j2 = j2
        layers, d_in = [], 1
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 7)
        with torch.no_grad():                      # start exactly at the analytic guess
            self.head.weight.zero_()
            self.head.bias.zero_()

        # Constants of the analytic spiral guess (same formulas as
        # Scenario.spiral_guess, re-implemented in torch for exact derivatives).
        self.tf = sc.tf_c
        self.vi = float(np.sqrt(cfg.MU_C / cfg.to_canonical(sc.r_init, "length")))
        vf = float(np.sqrt(cfg.MU_C / cfg.to_canonical(sc.r_target, "length")))
        self.dv = vf - self.vi
        assert abs(self.dv) > 1e-9, "initial and target orbits must differ"
        self.sgn = float(np.sign(sc.r_target - sc.r_init))
        self.ramp = sc.ramp_width
        tau_tab, th_tab = sc.theta_table()
        self.register_buffer("th_tab", torch.tensor(th_tab))
        self.n_tab = len(tau_tab)

        Xg, _ = sc.spiral_guess(np.linspace(0.0, 1.0, 2001))
        self.theta_scale = max(abs(Xg[1, -1]), 1.0)
        self.vr_scale = max(np.abs(Xg[2]).max(), 1e-6)
        self.m_dry = cfg.M_DRY_C
        self.T_max = cfg.T_MAX_C
        # Output scales: how far one unit of network output moves each state
        self.s_rel = 0.05          # relative change in r and v_theta

    def guess(self, tau):
        """Ramped spiral (r, theta, v_r, v_theta, m, T_theta) at tau (M,)."""
        W, Wp = cfg.ramp_profile(tau, self.ramp, xp=torch)
        v = self.vi + self.dv * W
        r = cfg.MU_C / v**2
        vr = -2.0 * cfg.MU_C * self.dv * Wp / (self.tf * v**3)
        m = torch.exp(-abs(self.dv) * W / cfg.C_EXHAUST_C)
        Tt = self.sgn * m * abs(self.dv) * Wp / self.tf
        # theta = t_f int v^3 dtau has no closed form: linear interpolation of a
        # fine table (its derivative is exact to ~1e-5 relative).
        pos = tau * (self.n_tab - 1)
        i0 = pos.detach().floor().long().clamp(0, self.n_tab - 2)
        w = pos - i0
        th = self.th_tab[i0] * (1 - w) + self.th_tab[i0 + 1] * w
        vt = torch.sqrt(cfg.MU_C / r + 1.5 * cfg.J2_EARTH * cfg.MU_C / r**3) if self.j2 else v
        return r, th, vr, vt, m, Tt

    def forward(self, tau):
        """tau: (M, 1). Returns states (5, M) and controls (2, M), canonical."""
        z = self.head(self.body(2.0 * tau - 1.0)).T          # (7, M)
        rg, thg, vrg, vtg, mg, Ttg = self.guess(tau.squeeze(-1))
        b0 = torch.atanh(torch.clamp(Ttg / self.T_max, -0.95, 0.95))

        r = rg * torch.exp(self.s_rel * z[0])
        th = thg + self.theta_scale * z[1]
        vr = vrg + self.vr_scale * z[2]
        vt = vtg * torch.exp(self.s_rel * z[3])
        m = self.m_dry + (mg - self.m_dry) * torch.exp(z[4])

        a, b = z[5], z[6] + b0
        rho = torch.sqrt(a**2 + b**2 + 1e-12)
        k = self.T_max * torch.tanh(rho) / rho
        return torch.stack([r, th, vr, vt, m]), torch.stack([k * a, k * b])


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
class TorchPerturbations:
    """Orbit-averaged perturbing accelerations in torch (same model as
    ephemeris.Perturbations.averaged): exact J2 plus Moon/Sun averaged over
    one revolution, with Moon/Sun positions tabulated on a fine tau grid."""

    def __init__(self, sc: cfg.Scenario, pert, n_grid: int = 4001, n_phi: int = 16):
        self.j2 = pert.j2
        self.j2_coef = pert.j2_coef
        self.bodies = []
        tau_g = np.linspace(0.0, 1.0, n_grid)
        if pert.moon or pert.sun:
            Rm, Rs = pert.third_body_positions(tau_g * sc.tf_c)
            if pert.moon:
                self.bodies.append((pert.mu_moon, torch.tensor(Rm)))
            if pert.sun:
                self.bodies.append((pert.mu_sun, torch.tensor(Rs)))
        self.n_grid = n_grid
        phi = torch.tensor(2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi)
        self.e_r = torch.stack([torch.cos(phi), torch.sin(phi), 0 * phi], dim=-1)   # (P, 3)
        self.e_t = torch.stack([-torch.sin(phi), torch.cos(phi), 0 * phi], dim=-1)

    def __call__(self, tau, r):
        """tau (M,), r (M,) -> (a_r, a_theta), each (M,)."""
        a_r = -self.j2_coef / r**4 if self.j2 else torch.zeros_like(r)
        a_t = torch.zeros_like(r)
        if self.bodies:
            pos = (tau.detach() * (self.n_grid - 1))
            i0 = pos.floor().long().clamp(0, self.n_grid - 2)
            w = (pos - i0).unsqueeze(-1)
            p = r[:, None, None] * self.e_r[None]                          # (M, P, 3)
            for mu, tab in self.bodies:
                R = tab[i0] * (1 - w) + tab[i0 + 1] * w                     # (M, 3)
                d = R[:, None, :] - p
                acc = mu * (d / d.norm(dim=-1, keepdim=True) ** 3
                            - (R / R.norm(dim=-1, keepdim=True) ** 3)[:, None, :])
                a_r = a_r + (acc * self.e_r).sum(-1).mean(-1)
                a_t = a_t + (acc * self.e_t).sum(-1).mean(-1)
        return a_r, a_t


class HardLoss:
    def __init__(self, sc: cfg.Scenario, model: HardPINN, pert=None):
        self.tf = sc.tf_c
        j2 = bool(pert is not None and pert.j2)
        self.pert = None if pert is None else TorchPerturbations(sc, pert)
        x_start = sc.initial_state_abs(j2)
        x_target = sc.target_state_abs(j2)
        self.x_start = torch.tensor(np.append(x_start, cfg.M0_C))
        self.x_target = torch.tensor(x_target)
        self.target_mask = torch.tensor(sc.terminal_mask())  # r, (theta), v_r, v_theta

        Xg, _ = sc.spiral_guess(np.array([0.0, 1.0]))
        dr = abs(x_target[0] - x_start[0])
        dv = abs(x_target[3] - x_start[3])
        fuel_guess = max(1.0 - Xg[4, -1], 1e-6)
        # ODE residual scales: characteristic rate of each state equation
        self.ode_scale = torch.tensor([
            model.vr_scale,                         # r_dot      ~ v_r
            model.theta_scale / self.tf,            # theta_dot  ~ mean angular rate
            cfg.T_MAX_C,                            # v_r_dot    ~ max thrust accel
            cfg.T_MAX_C,                            # v_theta_dot
            cfg.T_MAX_C / cfg.C_EXHAUST_C,          # m_dot      ~ max mass flow
        ]).unsqueeze(1)
        # Boundary residual scales: size of the transfer
        self.bc_scale0 = torch.tensor([dr, 1.0, dv, dv, fuel_guess])
        self.bc_scaleN = torch.tensor([dr, 1.0, dv, dv])

    def rhs(self, X, U, tau=None):
        r, th, vr, vt, m = X
        Tr, Tt = U
        Tmag = torch.sqrt(Tr**2 + Tt**2 + EPS_THRUST * cfg.T_MAX_C**2)
        a_r, a_t = self.pert(tau.squeeze(-1), r) if self.pert is not None else (0.0, 0.0)
        return torch.stack([
            vr,
            vt / r,
            Tr / m + vt**2 / r - cfg.MU_C / r**2 + a_r,
            Tt / m - vr * vt / r + a_t,
            -Tmag / cfg.C_EXHAUST_C,
        ])

    def ode_residual(self, model, tau):
        """Normalised residuals (5, M) at collocation points tau (M, 1)."""
        tau = tau.requires_grad_(True)
        X, U = model(tau)
        dX = torch.stack([
            torch.autograd.grad(X[i], tau, torch.ones_like(X[i]), create_graph=True)[0].squeeze(-1)
            for i in range(5)
        ]) / self.tf                                          # d/dt = (1/t_f) d/dtau
        return (dX - self.rhs(X, U, tau)) / self.ode_scale

    def __call__(self, model, tau, w_fuel, w_phys, w_bc):
        L_ode = self.ode_residual(model, tau).pow(2).mean()

        ends = torch.tensor([[0.0], [1.0]])
        Xe, _ = model(ends)
        e0 = (Xe[:, 0] - self.x_start) / self.bc_scale0
        eN = ((Xe[:4, 1] - torch.nan_to_num(self.x_target)) / self.bc_scaleN)[self.target_mask]
        L_bc = torch.cat([e0, eN]).pow(2).mean()

        fuel = (Xe[4, 0] - Xe[4, 1]) / Xe[4, 0]
        total = w_fuel * fuel + w_phys * L_ode + w_bc * L_bc
        return total, {"fuel": fuel.item(), "ode": L_ode.item(), "bc": L_bc.item()}


def collocation(M: int, random: bool):
    """M points in [0, 1]: stratified random (Adam) or a fixed uniform grid (L-BFGS)."""
    if random:
        return ((torch.arange(M) + torch.rand(M)) / M).unsqueeze(1)
    return torch.linspace(0.0, 1.0, M).unsqueeze(1)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(sc, args, pert=None):
    torch.manual_seed(args.seed)
    model = HardPINN(sc, args.width, args.depth, j2=bool(pert is not None and pert.j2))
    loss_fn = HardLoss(sc, model, pert)
    hist = {k: [] for k in ("total", "fuel", "ode", "bc", "lr", "phase")}

    def log(total, parts, lr, phase):
        hist["total"].append(total)
        hist["fuel"].append(parts["fuel"])
        hist["ode"].append(parts["ode"])
        hist["bc"].append(parts["bc"])
        hist["lr"].append(lr)
        hist["phase"].append(phase)

    t0 = time.perf_counter()

    # ---- Phase 1: Adam with cosine LR decay and fuel-weight warm-up ----
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.adam_steps, eta_min=args.lr * 1e-2)
    warm = max(1, int(args.fuel_warmup * args.adam_steps))
    for step in range(args.adam_steps):
        w_fuel = args.w_fuel * min(1.0, step / warm)
        opt.zero_grad()
        total, parts = loss_fn(model, collocation(args.M, True), w_fuel, args.w_phys, args.w_bc)
        total.backward()
        opt.step()
        sched.step()
        log(total.item(), parts, sched.get_last_lr()[0], 0)
        if step % args.log_every == 0 or step == args.adam_steps - 1:
            print(f"  adam {step:6d}  total {total.item():.4e}  fuel {parts['fuel']:.5f}  "
                  f"ode {parts['ode']:.3e}  bc {parts['bc']:.3e}  lr {sched.get_last_lr()[0]:.1e}")

    # ---- Phase 2: L-BFGS on a fixed grid ----
    if args.lbfgs_iters > 0:
        tau_fix = collocation(args.M, False)
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20, history_size=50,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                  tolerance_change=1e-14)
        last = {}

        def closure():
            lbfgs.zero_grad()
            total, parts = loss_fn(model, tau_fix, args.w_fuel, args.w_phys, args.w_bc)
            total.backward()
            last["total"], last["parts"] = total.item(), parts
            return total

        for it in range(0, args.lbfgs_iters, 20):
            lbfgs.step(closure)
            log(last["total"], last["parts"], 1.0, 1)
            p = last["parts"]
            print(f"  lbfgs {it+20:5d}  total {last['total']:.4e}  fuel {p['fuel']:.5f}  "
                  f"ode {p['ode']:.3e}  bc {p['bc']:.3e}")
            if not np.isfinite(last["total"]):
                print("  !! L-BFGS diverged; stopping")
                break

    train_time = time.perf_counter() - t0
    return model, loss_fn, {k: np.array(v) for k, v in hist.items()}, train_time


def evaluate(sc, model, loss_fn, n_eval):
    """Dense predictions (canonical) and the max autograd ODE residual."""
    tau = torch.linspace(0.0, 1.0, n_eval).unsqueeze(1)
    res = loss_fn.ode_residual(model, tau.clone())
    with torch.no_grad():
        X, U = model(tau)
    return tau.squeeze(1).numpy(), X.detach().numpy(), U.detach().numpy(), res.detach().abs().max(dim=1).values.numpy()


def main():
    p = argparse.ArgumentParser(description="Hard Problem PINN (nonlinear fuel-optimal transfer).")
    p.add_argument("--case", default="leo_geo", choices=list(cfg.SCENARIOS))
    p.add_argument("--tf-days", type=float, help="override transfer time")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--M", type=int, default=2000, help="collocation points")
    p.add_argument("--adam-steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lbfgs-iters", type=int, default=300)
    p.add_argument("--w-fuel", type=float, default=1.0)
    p.add_argument("--w-phys", type=float, default=1e5)
    p.add_argument("--w-bc", type=float, default=1e5)
    p.add_argument("--fuel-warmup", type=float, default=0.3, help="fraction of Adam steps to ramp w_fuel")
    p.add_argument("--n-eval", type=int, default=2001, help="output grid size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pert", default="none", choices=list(PERT_MODES),
                   help="perturbations in the physics loss: none (two-body), j2, full (J2 + Moon + Sun)")
    p.add_argument("--epoch", help="departure epoch, UTC ISO format (default: scenario epoch_utc)")
    p.add_argument("--log-every", type=int, default=500)
    args = p.parse_args()

    sc = cfg.SCENARIOS[args.case]
    if args.tf_days:
        import dataclasses
        sc = dataclasses.replace(sc, t_f=args.tf_days * cfg.DAY)
    if args.epoch:
        import dataclasses
        sc = dataclasses.replace(sc, epoch_utc=args.epoch)
    print(sc.summary())
    pert = make_perturbations(sc, args.pert)
    j2 = bool(pert is not None and pert.j2)
    if pert is not None:
        print(f"  perturbations: {pert.label()} (Moon/Sun orbit-averaged), epoch {sc.epoch_utc} UTC")
    print(f"  PINN {args.depth}x{args.width} tanh, M = {args.M}, Adam {args.adam_steps} + "
          f"L-BFGS {args.lbfgs_iters}, weights fuel/phys/bc = {args.w_fuel}/{args.w_phys}/{args.w_bc}")

    model, loss_fn, hist, train_time = train(sc, args, pert)
    tau, X, U, max_res = evaluate(sc, model, loss_fn, args.n_eval)

    # ---- SI conversion and report ----
    t = tau * sc.t_f
    X_si = np.vstack([cfg.to_si(X[0], "length"), X[1], cfg.to_si(X[2], "velocity"),
                      cfg.to_si(X[3], "velocity"), cfg.to_si(X[4], "mass")])
    U_si = cfg.to_si(U, "force")
    tgt = sc.target_state_abs(j2)
    r_err = cfg.to_si(X[0, -1] - tgt[0], "length")
    vr_err = cfg.to_si(X[2, -1] - tgt[2], "velocity")
    vt_err = cfg.to_si(X[3, -1] - tgt[3], "velocity")
    x0 = sc.initial_state_abs(j2)
    fuel_kg = X_si[4, 0] - X_si[4, -1]
    print(f"\n=== Hard PINN ({sc.name}) finished in {train_time:.1f} s ===")
    print(f"  fuel used           = {fuel_kg:.3f} kg  (final mass {X_si[4,-1]:.3f} kg)")
    print(f"  delta-v (rocket eq) = {cfg.ISP*cfg.G0*np.log(X_si[4,0]/X_si[4,-1]):,.1f} m/s")
    print(f"  initial-state error : r {cfg.to_si(X[0,0]-x0[0],'length')/1e3:+.3f} km, "
          f"v_r {cfg.to_si(X[2,0],'velocity'):+.3f} m/s, v_t {cfg.to_si(X[3,0]-x0[3],'velocity'):+.3f} m/s, "
          f"m {X_si[4,0]-cfg.M0:+.4f} kg")
    print(f"  final-state error   : r {r_err/1e3:+.3f} km, v_r {vr_err:+.3f} m/s, v_t {vt_err:+.3f} m/s")
    print(f"  max |T| = {np.hypot(*U_si).max():.4f} N, final theta = {X[1,-1]/(2*np.pi):.1f} revs")
    print("  max normalised ODE residual [r, theta, v_r, v_theta, m] = "
          + ", ".join(f"{v:.2e}" for v in max_res))

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"{sc.name}{result_suffix(args.pert)}"
    out = RESULTS_DIR / f"hard_pinn_{tag}.npz"
    np.savez(
        out,
        t=t, tau=tau, X=X_si, U=U_si, mass=X_si[4],
        X_canonical=X, U_canonical=U,
        loss_total=hist["total"], loss_fuel=hist["fuel"], loss_ode=hist["ode"], loss_bc=hist["bc"],
        loss_lr=hist["lr"], loss_phase=hist["phase"],
        max_ode_residual_normalised=max_res,
        fuel_kg=fuel_kg, final_r_error_m=r_err, final_vr_error_m_s=vr_err, final_vtheta_error_m_s=vt_err,
        solve_time_s=train_time, scenario=sc.name, t_f=sc.t_f,
        config=str(vars(args)), pert=args.pert, epoch_utc=sc.epoch_utc,
    )
    torch.save(model.state_dict(), RESULTS_DIR / f"hard_pinn_{tag}.pt")
    print(f"  saved {out.name} (+ model weights .pt) in results/")


if __name__ == "__main__":
    main()
