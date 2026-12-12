"""
perturbation_check.py
=====================
How much do the Moon, the Sun and Earth's J2 oblateness matter?

Takes the saved Hard NLP and Hard PINN thrust profiles (optimised for the
ideal two-body problem) and flies them through the nonlinear dynamics with
each perturbation switched on in turn, using DE440s ephemerides from data/
(see ephemeris.py). Reports how far each rollout ends from the target orbit
and plots how the radius drifts relative to the two-body rollout.

Outputs:
    results/perturbation_table_<case>.csv
    figures/<case>/perturbation_effect.png

Usage
-----
    python perturbation_check.py                         # leo_geo, epoch from data_config
    python perturbation_check.py --epoch 2027-06-15T00:00:00
    python perturbation_check.py --case close_test
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import data_config as cfg  # noqa: E402
from ephemeris import Ephemeris, Perturbations  # noqa: E402
from evaluate_and_plot import FIG_ROOT, RESULTS_DIR, ROOT, load_methods, orbit_errors, rollout  # noqa: E402

CONFIGS = [
    ("two-body", dict(moon=False, sun=False, j2=False)),
    ("J2", dict(moon=False, sun=False, j2=True)),
    ("Moon", dict(moon=True, sun=False, j2=False)),
    ("Sun", dict(moon=False, sun=True, j2=False)),
    ("Moon + Sun + J2", dict(moon=True, sun=True, j2=True)),
]
COLORS = {"J2": "#9467bd", "Moon": "#7f7f7f", "Sun": "#ff7f0e", "Moon + Sun + J2": "#d62728"}


def main():
    p = argparse.ArgumentParser(description="Fly saved Hard solutions through perturbed dynamics.")
    p.add_argument("--case", default="leo_geo", choices=list(cfg.SCENARIOS))
    p.add_argument("--epoch", help="departure epoch, UTC ISO format (default: scenario epoch_utc)")
    p.add_argument("--rk-method", default="DOP853")
    p.add_argument("--rtol", type=float, default=1e-9)
    p.add_argument("--n-plot", type=int, default=20_000)
    p.add_argument("--dpi", type=int, default=300)
    args = p.parse_args()

    sc = cfg.SCENARIOS[args.case]
    if args.epoch:
        sc = dataclasses.replace(sc, epoch_utc=args.epoch)
    methods = {k: v for k, v in load_methods(args.case).items() if k != "Easy QP"}
    if not methods:
        print("No Hard results found; run solve_hard_nlp.py / solve_hard_pinn.py first.")
        return
    sc = dataclasses.replace(sc, t_f=max(float(m["t"][-1]) for m in methods.values()))
    print(sc.summary())
    print(f"  departure epoch {sc.epoch_utc} UTC; spacecraft starts on the J2000 +X axis")

    eph = Ephemeris()
    rows, curves = [], {}
    for name, m in methods.items():
        for label, kw in CONFIGS:
            pert = Perturbations(sc, eph, **kw) if any(kw.values()) else None
            t0 = time.perf_counter()
            tr, Xr = rollout(sc, m["tu"], m["U"], m["mode"], args.rk_method, args.rtol, args.n_plot, pert=pert)
            dr, dv = orbit_errors(sc, Xr[:, -1], kw["j2"])
            curves[(name, label)] = (tr, Xr)
            rows.append({"Method": name, "Perturbations": label,
                         "Final radius error (km)": dr, "Final velocity error (m/s)": dv,
                         "Final v_r (m/s)": float(Xr[2, -1]),
                         "Fuel (kg)": float(Xr[4, 0] - Xr[4, -1])})
            print(f"  {name:9s} | {label:16s} | r err {dr:+10.2f} km | v err {dv:8.3f} m/s "
                  f"| {time.perf_counter()-t0:5.1f} s", flush=True)

    # ---- table ----
    table = RESULTS_DIR / f"perturbation_table_{args.case}.csv"
    with open(table, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})

    # ---- figure: radius drift vs the two-body rollout ----
    fig, axes = plt.subplots(1, len(methods), figsize=(6.5 * len(methods), 4.2), squeeze=False)
    for ax, name in zip(axes[0], methods):
        tb, Xb = curves[(name, "two-body")]
        for label, _ in CONFIGS[1:]:
            tr, Xr = curves[(name, label)]
            n = min(len(tb), len(tr))
            ax.plot(tr[:n] / cfg.DAY, (Xr[0, :n] - Xb[0, :n]) / 1e3, lw=0.8,
                    color=COLORS[label], label=label)
        ax.set_title(f"{name}: radius change caused by perturbations")
        ax.set_xlabel("time [days]")
        ax.set_ylabel(r"$r_{perturbed} - r_{two\text{-}body}$ [km]")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{sc.description}, departure {sc.epoch_utc} UTC (DE440s)")
    fig.tight_layout()
    fig_dir = FIG_ROOT / args.case
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "perturbation_effect.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  saved {table.relative_to(ROOT)} and {(fig_dir / 'perturbation_effect.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
