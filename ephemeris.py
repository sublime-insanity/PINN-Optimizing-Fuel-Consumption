"""
ephemeris.py
============
Moon and Sun positions from the JPL DE440s ephemeris CSVs in data/, plus the
perturbing accelerations they (and Earth's J2 oblateness) put on the
spacecraft in our planar polar model.

Data
----
data/csv_output/de440s/{earth,moon,sun}_trajectory.csv hold daily J2000
states relative to the solar-system barycenter (km, km/s, TDB seconds past
J2000 in `et_seconds`). Geocentric Moon/Sun vectors are formed by subtracting
Earth's state, then interpolated with cubic Hermite splines that use the
stored velocities, so daily samples are accurate to well under a kilometre.

Geometry
--------
The J2000 x-y plane is Earth's mean equator, which is the GEO plane, so the
planar spacecraft position is r (cos theta, sin theta, 0) in J2000 with
theta = 0 along +X at the scenario epoch. Third-body accelerations are
projected onto the radial and tangential directions; their out-of-plane (z)
part is dropped, which is a limitation of the 2D model.

Third-body acceleration (relative to Earth):
    a = mu_b [ (R_b - r) / |R_b - r|^3  -  R_b / |R_b|^3 ]
J2 in the equatorial plane is purely radial:
    a_r = -3/2 J2 mu R_E^2 / r^4

Usage
-----
    eph = Ephemeris()                                      # loads the CSVs once
    pert = Perturbations(scenario, eph, moon=True, sun=True, j2=True)
    a_r, a_t = pert(t_canonical, r_canonical, theta)       # canonical units
    python ephemeris.py                                     # magnitude check
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

import data_config as cfg

DATA_DIR = Path(__file__).resolve().parent / "data" / "csv_output" / "de440s"

# Gravitational parameters [m^3/s^2] (DE440) and Earth's J2 (EGM2008)
MU_MOON = 4.9028000661e12
MU_SUN = 1.32712440041279e20
J2_EARTH = cfg.J2_EARTH

J2000_UTC = np.datetime64("2000-01-01T11:58:55.816")   # UTC of ET = 0


def _load(body: str):
    path = DATA_DIR / f"{body}_trajectory.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the ephemeris data lives on the repo's main branch")
    num = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8))
    utc = np.loadtxt(path, delimiter=",", skiprows=1, usecols=0, dtype=str)
    return utc, num[:, 0], num[:, 1:4] * 1e3, num[:, 4:7] * 1e3      # -> m, m/s


class Ephemeris:
    """Geocentric Moon and Sun positions (J2000, metres) as functions of ET."""

    def __init__(self):
        utc, et, rE, vE = _load("earth")
        _, et_m, rM, vM = _load("moon")
        _, et_s, rS, vS = _load("sun")
        assert np.array_equal(et, et_m) and np.array_equal(et, et_s), "CSV time grids differ"
        self.et = et
        self.et_range = (et[0], et[-1])
        self.moon = CubicHermiteSpline(et, rM - rE, vM - vE, axis=0)
        self.sun = CubicHermiteSpline(et, rS - rE, vS - vE, axis=0)
        # UTC -> ET: the CSV rows give both, so interpolate (offset is constant between leap seconds)
        utc_s = (utc.astype("datetime64[ms]") - J2000_UTC) / np.timedelta64(1, "s")
        self._utc_s, self._et_tab = utc_s.astype(float), et

    def utc_to_et(self, utc: str) -> float:
        s = (np.datetime64(utc, "ms") - J2000_UTC) / np.timedelta64(1, "s")
        return float(np.interp(s, self._utc_s, self._et_tab))

    def check_window(self, et0: float, et1: float):
        if et0 < self.et_range[0] or et1 > self.et_range[1]:
            raise ValueError("mission window is outside the ephemeris coverage (1849-2150)")


class Perturbations:
    """Callable giving perturbing (a_r, a_theta) in canonical units at canonical
    time t (from the scenario epoch) for a spacecraft at (r, theta)."""

    def __init__(self, sc: cfg.Scenario, eph: Ephemeris | None = None,
                 moon: bool = True, sun: bool = True, j2: bool = True):
        self.moon, self.sun, self.j2 = moon, sun, j2
        self.eph = eph if (eph is not None or not (moon or sun)) else Ephemeris()
        if self.eph is not None:
            self.et0 = self.eph.utc_to_et(sc.epoch_utc)
            self.eph.check_window(self.et0, self.et0 + sc.t_f)
        self.mu_moon = MU_MOON / cfg.MU_EARTH          # canonical (mu_Earth = 1)
        self.mu_sun = MU_SUN / cfg.MU_EARTH
        self.j2_coef = 1.5 * J2_EARTH * cfg.MU_C * 1.0**2   # R_E = 1 canonical

    def label(self) -> str:
        parts = [n for n, on in (("Moon", self.moon), ("Sun", self.sun), ("J2", self.j2)) if on]
        return " + ".join(parts) if parts else "two-body"

    def third_body_positions(self, t):
        """Geocentric Moon and Sun positions (canonical, shape (..., 3)) at canonical time t."""
        et = self.et0 + cfg.to_si(t, "time")
        return self.eph.moon(et) / cfg.DU, self.eph.sun(et) / cfg.DU

    def averaged(self, t, r, n_phi: int = 16):
        """Orbit-averaged perturbation (a_r, a_theta) at canonical times t and radii r.

        J2 is exact (it does not depend on theta). The Moon and Sun terms are
        averaged over n_phi spacecraft phases around a circle of radius r, which
        removes the twice-per-revolution tidal oscillation that coarse
        collocation grids cannot resolve and keeps the slowly varying part.
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        r = np.atleast_1d(np.asarray(r, dtype=float))
        a_r = -self.j2_coef / r**4 if self.j2 else np.zeros_like(r)
        a_t = np.zeros_like(r)
        if self.moon or self.sun:
            phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
            c, s = np.cos(phi), np.sin(phi)
            e_r = np.stack([c, s, 0 * c], axis=-1)                    # (P, 3)
            e_t = np.stack([-s, c, 0 * c], axis=-1)
            pos = r[:, None, None] * e_r[None]                        # (K, P, 3)
            Rm, Rs = self.third_body_positions(t)                     # (K, 3)
            for on, R, mu in ((self.moon, Rm, self.mu_moon), (self.sun, Rs, self.mu_sun)):
                if not on:
                    continue
                d = R[:, None, :] - pos
                acc = mu * (d / np.linalg.norm(d, axis=-1, keepdims=True) ** 3
                            - (R / np.linalg.norm(R, axis=-1, keepdims=True) ** 3)[:, None, :])
                a_r = a_r + np.mean(np.sum(acc * e_r, axis=-1), axis=1)
                a_t = a_t + np.mean(np.sum(acc * e_t, axis=-1), axis=1)
        return a_r, a_t

    def averaged_with_dr(self, t, r, n_phi: int = 16):
        """averaged() plus its derivatives with respect to r (central differences)."""
        a_r, a_t = self.averaged(t, r, n_phi)
        h = 1e-6 * np.atleast_1d(r)
        ap_r, ap_t = self.averaged(t, r + h, n_phi)
        am_r, am_t = self.averaged(t, r - h, n_phi)
        return a_r, a_t, (ap_r - am_r) / (2 * h), (ap_t - am_t) / (2 * h)

    def __call__(self, t, r, th):
        r = np.asarray(r, dtype=float)
        th = np.asarray(th, dtype=float)
        a_r = np.zeros(np.broadcast(t, r, th).shape)
        a_t = np.zeros_like(a_r)
        if self.j2:
            a_r = a_r - self.j2_coef / r**4
        if self.moon or self.sun:
            c, s = np.cos(th), np.sin(th)
            pos = np.stack([r * c, r * s, np.zeros_like(r * c)], axis=-1)
            e_r = np.stack([c, s, np.zeros_like(c)], axis=-1)
            e_t = np.stack([-s, c, np.zeros_like(c)], axis=-1)
            Rm, Rs = self.third_body_positions(t)
            for on, R, mu in ((self.moon, Rm, self.mu_moon), (self.sun, Rs, self.mu_sun)):
                if not on:
                    continue
                d = R - pos
                acc = mu * (d / np.linalg.norm(d, axis=-1, keepdims=True) ** 3
                            - R / np.linalg.norm(R, axis=-1, keepdims=True) ** 3)
                a_r = a_r + np.sum(acc * e_r, axis=-1)
                a_t = a_t + np.sum(acc * e_t, axis=-1)
        return a_r, a_t


# Perturbation modes shared by the Hard solvers and the evaluation scripts
PERT_MODES = {
    "none": None,                                    # ideal two-body problem
    "j2": dict(moon=False, sun=False, j2=True),      # Earth oblateness only
    "full": dict(moon=True, sun=True, j2=True),      # J2 + DE440s Moon and Sun
}


def make_perturbations(sc: cfg.Scenario, mode: str, eph: Ephemeris | None = None):
    """Perturbations for a mode name ('none' -> None)."""
    kw = PERT_MODES[mode]
    return None if kw is None else Perturbations(sc, eph, **kw)


def result_suffix(mode: str) -> str:
    """File-name suffix for a perturbation mode: '' for 'none', else '_<mode>'."""
    return "" if mode == "none" else f"_{mode}"


if __name__ == "__main__":
    sc = cfg.SCENARIOS["leo_geo"]
    eph = Ephemeris()
    print(f"Loaded DE440s: ET {eph.et_range[0]:.3e} .. {eph.et_range[1]:.3e} s "
          f"({len(eph.et)} daily samples)")
    print(f"Scenario epoch {sc.epoch_utc} UTC -> ET {eph.utc_to_et(sc.epoch_utc):.3f} s")
    Rm = eph.moon(eph.utc_to_et(sc.epoch_utc))
    print(f"  geocentric Moon distance at epoch: {np.linalg.norm(Rm)/1e3:,.0f} km")
    thrust_acc = cfg.T_MAX / cfg.M0
    print(f"\nPeak perturbing acceleration vs thrust acceleration ({thrust_acc*1e3:.1f} mm/s^2):")
    th = np.linspace(0, 2 * np.pi, 361)
    for name, r_si in (("LEO", sc.r_init), ("GEO", sc.r_target)):
        r = float(cfg.to_canonical(r_si, "length"))
        for lab, kw in (("Moon", dict(moon=True, sun=False, j2=False)),
                        ("Sun", dict(moon=False, sun=True, j2=False)),
                        ("J2", dict(moon=False, sun=False, j2=True))):
            p = Perturbations(sc, eph, **kw)
            ar, at = p(0.0, np.full_like(th, r), th)
            amax = float(cfg.to_si(np.max(np.hypot(ar, at)), "acceleration"))
            print(f"  {name} {lab:>4}: {amax*1e3:8.4f} mm/s^2  ({100*amax/thrust_acc:7.2f} % of thrust)")
