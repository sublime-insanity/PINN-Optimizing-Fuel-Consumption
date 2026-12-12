"""
data_config.py
==============
Shared configuration for the LEO -> GEO low-thrust transfer project.

Contents
--------
* Physical constants (SI)
* Canonical (dimensionless) units: DU = R_E, TU = sqrt(R_E^3 / mu), MU = m0
  -> mu = 1, R_E = 1, m0 = 1 in canonical units
* to_canonical / to_si conversion helpers
* Transfer scenarios (LEO -> GEO, plus a close-orbit test case)
* Nonlinear polar equations of motion (reference for validation and the Hard PINN)
* Linearized LTI model (A_c, B_c) about a circular reference orbit r0, and its
  discretization (A, B) by exact zero-order hold or forward Euler

State conventions
-----------------
Nonlinear state : x = [r, theta, v_r, v_theta, m]
Linearized state: dx = [dr, dtheta, dv_r, dv_theta]   (mass held at m0)
Control         : u = [T_r, T_theta]                  (thrust, N in SI)

Run `python data_config.py` to print the scenarios and self-check the
linearization against a finite-difference Jacobian of the nonlinear dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import cont2discrete

# --------------------------------------------------------------------------
# 1. Physical constants (SI)
# --------------------------------------------------------------------------
MU_EARTH = 3.986004418e14   # m^3/s^2   (GM of Earth)
R_EARTH = 6.378137e6        # m         (WGS-84 equatorial radius)
G0 = 9.80665                # m/s^2     (standard gravity)
ISP = 3000.0                # s         (electric propulsion)
M0 = 1000.0                 # kg        (initial spacecraft mass)
T_MAX = 1.0                 # N         (max thrust per axis in Easy QP; max |T| in Hard)
M_DRY = 500.0               # kg        (dry mass; Hard problem enforces m >= M_DRY)
J2_EARTH = 1.08262668e-3    # -         (Earth oblateness, EGM2008)

DAY = 86400.0               # s

# Reference orbit radii (SI)
R_LEO = R_EARTH + 400e3     # 400 km altitude circular LEO   (6778.137 km)
R_GEO = 42164.137e3         # geostationary radius            (sidereal-day period)

# --------------------------------------------------------------------------
# 2. Canonical units
# --------------------------------------------------------------------------
DU = R_EARTH                         # distance unit  [m]
TU = np.sqrt(R_EARTH**3 / MU_EARTH)  # time unit      [s]  (~806.8 s)
MU_UNIT = M0                         # mass unit      [kg]
VU = DU / TU                         # velocity unit  [m/s]  (~7905 m/s)
AU = DU / TU**2                      # accel unit     [m/s^2] (~9.80 m/s^2)
FU = MU_UNIT * AU                    # force unit     [N]    (~9798 N)

_UNIT_SCALE = {
    "length": DU,
    "time": TU,
    "mass": MU_UNIT,
    "velocity": VU,
    "acceleration": AU,
    "force": FU,
    "mu": DU**3 / TU**2,
    "angular_rate": 1.0 / TU,
    "angle": 1.0,
    "energy_sum": FU**2,             # sum of T^2 (objective of the Easy QP)
}


def to_canonical(value, kind: str):
    """Convert an SI quantity (scalar or array) to canonical units.

    kind: one of 'length', 'time', 'mass', 'velocity', 'acceleration',
          'force', 'mu', 'angular_rate', 'angle', 'energy_sum'.
    """
    return np.asarray(value, dtype=float) / _UNIT_SCALE[kind]


def to_si(value, kind: str):
    """Convert a canonical-unit quantity back to SI. See to_canonical for kinds."""
    return np.asarray(value, dtype=float) * _UNIT_SCALE[kind]


def state_to_si(dx: np.ndarray) -> np.ndarray:
    """Convert linearized states [dr, dtheta, dv_r, dv_theta] (rows) to SI."""
    dx = np.asarray(dx, dtype=float)
    scale = np.array([DU, 1.0, VU, VU]).reshape(-1, *([1] * (dx.ndim - 1)))
    return dx * scale


# Canonical-unit constants
MU_C = 1.0
M0_C = 1.0
T_MAX_C = float(to_canonical(T_MAX, "force"))
ISP_C = float(to_canonical(ISP, "time"))
G0_C = float(to_canonical(G0, "acceleration"))
M_DRY_C = float(to_canonical(M_DRY, "mass"))
C_EXHAUST_C = ISP_C * G0_C          # effective exhaust velocity (canonical)


def circular_speed(r, j2: bool = False):
    """Circular speed at canonical radius r in the equatorial plane.
    With J2 the extra inward pull 3/2 J2 mu R_E^2 / r^4 (R_E = 1) raises it."""
    r = np.asarray(r, dtype=float)
    return np.sqrt(MU_C / r + (1.5 * J2_EARTH * MU_C / r**3 if j2 else 0.0))


# --------------------------------------------------------------------------
# 3. Scenarios
# --------------------------------------------------------------------------
@dataclass
class Scenario:
    """One circular-to-circular coplanar transfer (all inputs in SI)."""

    name: str
    r_init: float                 # m
    r_target: float               # m
    t_f: float                    # s, transfer horizon
    N: int                        # number of discrete steps
    r_ref: float | None = None    # m, linearization radius r0 (default: midpoint)
    theta_final: float | None = None  # rad, None -> final angle left free
    description: str = ""
    epoch_utc: str = "2027-01-01T00:00:00"  # departure epoch (used only by ephemeris perturbations)

    # derived (canonical) quantities, filled in __post_init__
    r0: float = field(init=False)
    n: float = field(init=False)
    dt: float = field(init=False)

    def __post_init__(self):
        r_ref = self.r_ref if self.r_ref is not None else 0.5 * (self.r_init + self.r_target)
        self.r0 = float(to_canonical(r_ref, "length"))
        self.n = np.sqrt(MU_C / self.r0**3)
        self.dt = float(to_canonical(self.t_f, "time")) / self.N

    # ---- canonical boundary conditions (absolute nonlinear state) ----
    def initial_state_abs(self, j2: bool = False) -> np.ndarray:
        """[r, theta, v_r, v_theta] of the initial circular orbit (canonical).
        j2=True uses the J2-corrected circular speed."""
        r = float(to_canonical(self.r_init, "length"))
        return np.array([r, 0.0, 0.0, float(circular_speed(r, j2))])

    def target_state_abs(self, j2: bool = False) -> np.ndarray:
        """[r, theta, v_r, v_theta] of the target circular orbit (canonical).
        theta is NaN when the final angle is free. j2 as in initial_state_abs."""
        r = float(to_canonical(self.r_target, "length"))
        th = np.nan if self.theta_final is None else self.theta_final
        return np.array([r, th, 0.0, float(circular_speed(r, j2))])

    # ---- canonical boundary conditions (linearized perturbation state) ----
    def reference_state(self) -> np.ndarray:
        """Reference circular orbit [r0, 0, 0, r0*n] (theta measured relative to it)."""
        return np.array([self.r0, 0.0, 0.0, self.r0 * self.n])

    def x0(self) -> np.ndarray:
        """Initial perturbation state dx_0 = [r_init - r0, 0, 0, v_init - r0 n]."""
        return self.initial_state_abs() - self.reference_state()

    def xN(self) -> np.ndarray:
        """Target perturbation state dx_N (dtheta entry NaN if free)."""
        return self.target_state_abs() - self.reference_state()

    def terminal_mask(self) -> np.ndarray:
        """Boolean mask of which terminal state components are constrained."""
        return np.array([True, self.theta_final is not None, True, True])

    def matrices(self, method: str = "zoh"):
        """Discrete (A, B) in canonical units for this scenario."""
        A_c, B_c = continuous_matrices(self.r0, M0_C, MU_C)
        return discretize(A_c, B_c, self.dt, method)

    @property
    def tf_c(self) -> float:
        """Transfer time in canonical units."""
        return float(to_canonical(self.t_f, "time"))

    @property
    def ramp_width(self) -> float:
        """Fraction of t_f over which the guess ramps thrust up/down at each end:
        at least 3 orbital periods of the slower end orbit (so the spiral stays
        quasi-static and starts/ends with v_r = 0), between 5% and 30% of t_f."""
        P = 2 * np.pi * np.sqrt(max(self.r_init, self.r_target) ** 3 / MU_EARTH)
        return float(np.clip(3 * P / self.t_f, 0.05, 0.3))

    def spiral_guess(self, tau, j2: bool = False):
        """Quasi-circular low-thrust spiral, used to initialise the Hard PINN and NLP.

        Tangential acceleration a(t) = |dv| W'(tau) / t_f follows a smooth ramp
        profile W (see ramp_profile), so the circular speed is
        v = v_init + dv W(tau) and r = mu / v^2. Because W'(0) = W'(1) = 0, the
        guess starts and ends on the circular orbits with v_r = 0 and no thrust.
        Mass follows the rocket equation. With j2=True, v_theta is replaced by
        the J2-corrected circular speed at r(tau). Returns canonical arrays
        X = [r, theta, v_r, v_theta, m] (5 x len) and U = [T_r, T_theta] (2 x len)
        at normalised times tau in [0, 1].
        """
        tau = np.asarray(tau, dtype=float)
        tf, d = self.tf_c, self.ramp_width
        vi = np.sqrt(MU_C / to_canonical(self.r_init, "length"))
        vf = np.sqrt(MU_C / to_canonical(self.r_target, "length"))
        dv = vf - vi
        W, Wp = ramp_profile(tau, d)
        v = vi + dv * W
        r = MU_C / v**2
        v_r = -2.0 * MU_C * dv * Wp / (tf * v**3)
        theta = np.interp(tau, *self.theta_table())
        m = np.exp(-abs(dv) * W / C_EXHAUST_C)
        T_t = np.sign(self.r_target - self.r_init) * m * abs(dv) * Wp / tf
        v_t = circular_speed(r, True) if j2 else v
        X = np.vstack([r, theta, v_r, v_t, m])
        U = np.vstack([np.zeros_like(tau), T_t])
        return X, U

    def theta_table(self, n: int = 20001):
        """(tau, theta) table of the spiral guess: theta = t_f * int v^3/mu dtau."""
        tau = np.linspace(0.0, 1.0, n)
        vi = np.sqrt(MU_C / to_canonical(self.r_init, "length"))
        vf = np.sqrt(MU_C / to_canonical(self.r_target, "length"))
        W, _ = ramp_profile(tau, self.ramp_width)
        rate = self.tf_c * (vi + (vf - vi) * W) ** 3 / MU_C
        theta = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(tau))])
        return tau, theta

    def summary(self) -> str:
        return (
            f"[{self.name}] {self.description}\n"
            f"  r_init = {self.r_init/1e3:,.1f} km, r_target = {self.r_target/1e3:,.1f} km, "
            f"r0 = {to_si(self.r0,'length')/1e3:,.1f} km\n"
            f"  t_f = {self.t_f/DAY:.3f} days, N = {self.N}, dt = {to_si(self.dt,'time'):.1f} s, "
            f"theta_N {'free' if self.theta_final is None else f'= {self.theta_final:.3f} rad'}\n"
            f"  ideal circular dv = {abs(np.sqrt(MU_EARTH/self.r_init)-np.sqrt(MU_EARTH/self.r_target)):,.1f} m/s, "
            f"max accel = {T_MAX/M0*1e3:.2f} mm/s^2"
        )


SCENARIOS: dict[str, Scenario] = {
    # Linearization around a single r0 is a poor approximation for a 6x change in
    # radius; this case is kept because it is the actual mission. Use the nonlinear
    # check in solve_easy_qp.py to see how far the linear answer is from reality.
    "leo_geo": Scenario(
        name="leo_geo",
        r_init=R_LEO,
        r_target=R_GEO,
        t_f=120 * DAY,
        N=2000,
        description="400 km LEO -> GEO, linearized about the midpoint radius",
    ),
    # Small radius change where the linear model is accurate: use this to
    # validate solvers and PINNs before trusting the LEO->GEO numbers.
    "close_test": Scenario(
        name="close_test",
        r_init=7000e3,
        r_target=7050e3,
        t_f=1.0 * DAY,
        N=500,
        description="7000 km -> 7050 km close-orbit test (linearization valid)",
    ),
}


def ramp_profile(tau, d: float, xp=np):
    """Smooth 0 -> 1 profile W(tau) on [0, 1] and its derivative W'(tau).

    W' is proportional to a 'trapezoid with sin^2 edges': it rises from 0 over
    [0, d], stays flat, and falls back to 0 over [1-d, 1]. W(0) = 0, W(1) = 1,
    W'(0) = W'(1) = 0. Works with numpy (xp=np) or torch (xp=torch) tensors.
    """
    pi = np.pi
    total = 1.0 - d                                  # integral of the unnormalised w

    def up_int(x):                                   # int_0^x sin^2(pi s / 2d) ds
        return x / 2 - d / (2 * pi) * xp.sin(pi * x / d)

    lo = tau < d
    hi = tau > 1.0 - d
    w = xp.where(lo, xp.sin(pi * tau / (2 * d)) ** 2,
                 xp.where(hi, xp.sin(pi * (1.0 - tau) / (2 * d)) ** 2, tau * 0 + 1.0))
    I = xp.where(lo, up_int(tau),
                 xp.where(hi, total - up_int(1.0 - tau), d / 2 + (tau - d)))
    return I / total, w / total


# --------------------------------------------------------------------------
# 4. Dynamics
# --------------------------------------------------------------------------
def nonlinear_rhs(t, x, u, mu=MU_C, isp=ISP_C, g0=G0_C, pert=None):
    """Polar equations of motion with mass depletion (canonical units by default).

    x = [r, theta, v_r, v_theta, m], u = [T_r, T_theta].
    Pass a 4-element x to integrate with constant mass (m = 1 canonical).
    pert: optional callable (t, r, theta) -> (a_r, a_theta) adding perturbing
    accelerations, e.g. ephemeris.Perturbations (Moon, Sun, J2).
    """
    r, th, vr, vt = x[:4]
    m = x[4] if len(x) > 4 else M0_C
    Tr, Tt = u
    ar, at = pert(t, r, th) if pert is not None else (0.0, 0.0)
    dx = [
        vr,
        vt / r,
        Tr / m + vt**2 / r - mu / r**2 + ar,
        Tt / m - vr * vt / r + at,
    ]
    if len(x) > 4:
        dx.append(-np.hypot(Tr, Tt) / (isp * g0))
    return np.array(dx)


def continuous_matrices(r0: float, m0: float = M0_C, mu: float = MU_C):
    """Linearization of the 4-state polar dynamics about a circular orbit r0.

    State dx = [dr, dtheta, dv_r, dv_theta]. Partial derivatives at
    (r0, v_r = 0, v_theta = r0 n):
        d(theta_dot)/dr       = -v_theta/r^2         = -n/r0
        d(theta_dot)/dv_theta = 1/r                  = 1/r0
        d(v_r_dot)/dr         = -v_theta^2/r^2 + 2 mu/r^3 = n^2
        d(v_r_dot)/dv_theta   = 2 v_theta/r          = 2n
        d(v_theta_dot)/dv_r   = -v_theta/r           = -n

    Note: the (3,1) entry is n^2, not 3n^2, because the state uses the
    tangential *velocity* perturbation dv_theta. The familiar 3n^2 of the
    Clohessy-Wiltshire/Hill equations appears only when the state uses the
    angular-rate perturbation (dtheta_dot) instead. With n^2, neighbouring
    circular orbits are equilibria of the linear model, as they should be.
    """
    n = np.sqrt(mu / r0**3)
    A_c = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-n / r0, 0.0, 0.0, 1.0 / r0],
            [n**2, 0.0, 0.0, 2.0 * n],
            [0.0, 0.0, -n, 0.0],
        ]
    )
    B_c = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0 / m0, 0.0],
            [0.0, 1.0 / m0],
        ]
    )
    return A_c, B_c


def discretize(A_c, B_c, dt: float, method: str = "zoh"):
    """Discrete-time (A, B) for x_{k+1} = A x_k + B u_k.

    method 'zoh'  : exact zero-order hold (control constant over each step)
    method 'euler': forward Euler, A = I + dt A_c, B = dt B_c
    """
    if method == "zoh":
        nx, nu = B_c.shape
        A, B, *_ = cont2discrete((A_c, B_c, np.eye(nx), np.zeros((nx, nu))), dt, method="zoh")
        return A, B
    if method == "euler":
        return np.eye(A_c.shape[0]) + dt * A_c, dt * B_c
    raise ValueError(f"unknown discretization method: {method!r}")


# --------------------------------------------------------------------------
# 5. Self-check
# --------------------------------------------------------------------------
def _jacobian_check(r0: float, eps: float = 1e-7) -> float:
    """Max abs difference between analytic A_c and a finite-difference Jacobian."""
    n = np.sqrt(MU_C / r0**3)
    x_ref = np.array([r0, 0.0, 0.0, r0 * n])
    A_c, _ = continuous_matrices(r0)
    J = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = eps
        J[:, j] = (nonlinear_rhs(0, x_ref + e, (0, 0)) - nonlinear_rhs(0, x_ref - e, (0, 0))) / (2 * eps)
    return float(np.max(np.abs(J - A_c)))


if __name__ == "__main__":
    print(f"Canonical units: DU = {DU:.1f} m, TU = {TU:.3f} s, VU = {VU:.3f} m/s, FU = {FU:.2f} N")
    print(f"T_max = {T_MAX} N = {T_MAX_C:.4e} canonical\n")
    for sc in SCENARIOS.values():
        print(sc.summary())
        err = _jacobian_check(sc.r0)
        print(f"  A_c vs finite-difference Jacobian: max |diff| = {err:.2e}")
        assert err < 1e-6, "linearization does not match nonlinear dynamics"
        A, B = sc.matrices("zoh")
        print(f"  x0 (canonical) = {np.round(sc.x0(), 6)}")
        print(f"  xN (canonical) = {np.round(sc.xN(), 6)}\n")
