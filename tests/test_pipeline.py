"""
Fast checks of the physics and every solver (about a minute on a laptop).

    python -m pytest -q            # from the project folder

Tests that need the DE440s data in data/ are skipped if it is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_config as cfg  # noqa: E402

HAS_EPHEMERIS = (ROOT / "data" / "csv_output" / "de440s" / "moon_trajectory.csv").exists()
needs_data = pytest.mark.skipif(not HAS_EPHEMERIS, reason="DE440s CSVs not found in data/")


def fd_jacobian(fun, z, eps=1e-6):
    f0 = fun(z)
    J = np.zeros((len(f0), len(z)))
    for i in range(len(z)):
        zp, zm = z.copy(), z.copy()
        zp[i] += eps
        zm[i] -= eps
        J[:, i] = (fun(zp) - fun(zm)) / (2 * eps)
    return J


# --------------------------------------------------------------------------
# data_config
# --------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(cfg.SCENARIOS))
def test_linearization_matches_nonlinear_jacobian(case):
    assert cfg._jacobian_check(cfg.SCENARIOS[case].r0) < 1e-6


def test_canonical_units_round_trip():
    for kind in ("length", "time", "velocity", "acceleration", "force", "mass"):
        assert np.isclose(cfg.to_si(cfg.to_canonical(123.456, kind), kind), 123.456)
    assert np.isclose(cfg.MU_EARTH / cfg.to_si(1.0, "mu"), 1.0)


def test_neighbouring_circular_orbit_is_equilibrium_of_linear_model():
    """With the n^2 entry, a slightly larger circular orbit must not accelerate."""
    sc = cfg.SCENARIOS["close_test"]
    A_c, _ = cfg.continuous_matrices(sc.r0)
    dr = 1e-4
    dv = np.sqrt(1 / (sc.r0 + dr)) - sc.r0 * sc.n
    assert abs((A_c @ np.array([dr, 0, 0, dv]))[2]) < 1e-8


def test_spiral_guess_flies_to_target():
    """The ramped spiral thrust, flown through the true dynamics, reaches the target orbit."""
    from scipy.integrate import solve_ivp

    sc = cfg.SCENARIOS["close_test"]
    tau = np.linspace(0, 1, 4001)
    X, U = sc.spiral_guess(tau)
    tt = tau * sc.tf_c
    sol = solve_ivp(lambda t, s: cfg.nonlinear_rhs(t, s, (0.0, np.interp(t, tt, U[1]))),
                    (0, sc.tf_c), X[:, 0], method="DOP853", rtol=1e-10, atol=1e-12)
    r_err_km = cfg.to_si(sol.y[0, -1] - sc.target_state_abs()[0], "length") / 1e3
    assert abs(r_err_km) < 1.0
    assert X[2, 0] == 0.0 and abs(X[2, -1]) < 1e-12          # v_r = 0 at both ends


# --------------------------------------------------------------------------
# Easy QP
# --------------------------------------------------------------------------
def test_easy_qp_close_test_matches_nonlinear_dynamics():
    from solve_easy_qp import build_and_solve, propagate_nonlinear

    sc = cfg.SCENARIOS["close_test"]
    res = build_and_solve(sc)
    assert res["status"] == "optimal"
    assert np.abs(res["U"]).max() <= cfg.T_MAX_C * (1 + 1e-6)
    nl = propagate_nonlinear(sc, res["U"])
    r_err_m = cfg.to_si(nl[0, -1] - sc.target_state_abs()[0], "length")
    assert abs(r_err_m) < 100.0                                 # linear model valid here


# --------------------------------------------------------------------------
# Hard NLP
# --------------------------------------------------------------------------
def test_nlp_jacobians_match_finite_differences():
    from solve_hard_nlp import Collocation, initial_guess

    sc = cfg.SCENARIOS["leo_geo"]
    prob = Collocation(sc, 8)
    X, U = initial_guess(sc, 8, "spiral")
    z = prob.pack(X, U) + 1e-2 * np.random.default_rng(0).standard_normal(prob.nz)
    J = prob.eq_jac(z)
    assert np.abs(fd_jacobian(prob.eq, z) - J).max() < 1e-5 * max(1.0, np.abs(J).max())
    assert np.abs(fd_jacobian(prob.ineq, z) - prob.ineq_jac(z)).max() < 1e-6


@needs_data
def test_nlp_jacobians_with_perturbations():
    from ephemeris import make_perturbations
    from solve_hard_nlp import Collocation, initial_guess

    sc = cfg.SCENARIOS["leo_geo"]
    prob = Collocation(sc, 8, make_perturbations(sc, "full"))
    X, U = initial_guess(sc, 8, "spiral", j2=True)
    z = prob.pack(X, U) + 1e-2 * np.random.default_rng(1).standard_normal(prob.nz)
    J = prob.eq_jac(z)
    assert np.abs(fd_jacobian(prob.eq, z) - J).max() < 1e-5 * max(1.0, np.abs(J).max())


def test_nlp_close_test_converges_to_known_fuel():
    from scipy.optimize import minimize

    from solve_hard_nlp import Collocation, initial_guess

    sc = cfg.SCENARIOS["close_test"]
    prob = Collocation(sc, 40)
    X, U = initial_guess(sc, 40, "spiral")
    res = minimize(prob.obj, prob.pack(X, U), jac=prob.obj_grad, method="SLSQP", bounds=prob.bounds(),
                   constraints=[{"type": "eq", "fun": prob.eq, "jac": prob.eq_jac},
                                {"type": "ineq", "fun": prob.ineq, "jac": prob.ineq_jac}],
                   options={"maxiter": 300, "ftol": 1e-7})
    assert res.success
    Xo, _ = prob.unpack(res.x)
    fuel_kg = cfg.to_si(Xo[4, 0] - Xo[4, -1], "mass")
    assert abs(fuel_kg - 0.911) < 0.01                          # rocket equation for 26.8 m/s
    assert np.abs(prob.eq(res.x)).max() < 1e-6


# --------------------------------------------------------------------------
# Hard PINN
# --------------------------------------------------------------------------
def test_pinn_outputs_respect_constraints_and_loss_is_finite():
    import torch

    from solve_hard_pinn import HardLoss, HardPINN

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    sc = cfg.SCENARIOS["leo_geo"]
    model = HardPINN(sc, width=32, depth=2)
    with torch.no_grad():                                       # large random head: stress constraints
        model.head.weight.normal_(0, 2.0)
    tau = torch.linspace(0, 1, 501).unsqueeze(1)
    X, U = model(tau)
    assert (X[0] > 0).all() and (X[3] > 0).all()
    assert (X[4] > cfg.M_DRY_C).all()
    assert (torch.hypot(U[0], U[1]) < cfg.T_MAX_C).all()

    fresh = HardPINN(sc, width=32, depth=2)
    loss_fn = HardLoss(sc, fresh)
    total, parts = loss_fn(fresh, tau.clone(), 1.0, 1e5, 1e5)
    total.backward()
    assert np.isfinite(total.item())
    assert parts["bc"] < 1e-12                                  # zero-initialised head = exact guess BCs
    assert fresh.head.weight.grad is not None


# --------------------------------------------------------------------------
# Ephemeris and perturbations
# --------------------------------------------------------------------------
@needs_data
def test_ephemeris_epoch_and_moon_distance():
    from ephemeris import Ephemeris

    eph = Ephemeris()
    et = eph.utc_to_et("2027-01-01T00:00:00")
    assert abs(et - 852033669.184) < 1e-3                       # includes TT - UTC = 69.184 s
    d_km = np.linalg.norm(eph.moon(et)) / 1e3
    assert 356_000 < d_km < 407_000


@needs_data
def test_orbit_averaged_matches_mean_of_exact_and_torch_matches_numpy():
    import torch

    from ephemeris import make_perturbations
    from solve_hard_pinn import TorchPerturbations

    torch.set_default_dtype(torch.float64)
    sc = cfg.SCENARIOS["leo_geo"]
    pert = make_perturbations(sc, "full")
    r = 4.0
    th = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    ar, _ = pert(1000.0, np.full_like(th, r), th)
    avg_r, avg_t = pert.averaged([1000.0], [r])
    assert np.isclose(ar.mean(), avg_r[0], rtol=1e-6)
    assert abs(avg_t[0]) < 1e-15

    tp = TorchPerturbations(sc, pert)
    tau = np.array([0.0, 0.37, 0.81, 1.0])
    rr = np.array([1.1, 3.0, 5.5, 6.6])
    a_np = pert.averaged(tau * sc.tf_c, rr)
    a_t = tp(torch.tensor(tau), torch.tensor(rr))
    assert np.allclose(a_np[0], a_t[0].numpy(), rtol=1e-7)


def test_j2_raises_circular_speed_by_textbook_amount():
    r = float(cfg.to_canonical(cfg.R_LEO, "length"))
    gain = cfg.to_si(cfg.circular_speed(r, True) - cfg.circular_speed(r, False), "velocity")
    assert 5.0 < gain < 6.0                                     # ~5.5 m/s at 400 km
