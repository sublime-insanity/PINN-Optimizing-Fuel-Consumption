#!/usr/bin/env python3
"""
Batch BSP-to-CSV Converter for NAIF SPICE Planetary Ephemeris Kernels.

Iterates over every BSP file in the kernels directory, discovers all bodies
and their time coverage, then exports state vectors (position + velocity
relative to Solar System Barycenter) to CSV files organized by ephemeris.

Usage:
    python convert_all.py                        # default: daily sampling
    python convert_all.py --step 3600            # 1-hour sampling
    python convert_all.py --step 86400 --frame ECLIPJ2000
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spiceypy as spice

# ---------------------------------------------------------------------------
# Paths (relative to this script's location)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
KERNEL_SPK_DIR = SCRIPT_DIR / "kernels" / "spk" / "planets"
LSK_DIR = SCRIPT_DIR / "kernels" / "lsk"
CSV_OUTPUT_DIR = SCRIPT_DIR / "csv_output"

# ---------------------------------------------------------------------------
# NAIF body-name overrides for cleaner file names
# ---------------------------------------------------------------------------
FRIENDLY_NAMES = {
    1: "mercury_barycenter",
    2: "venus_barycenter",
    3: "earth_barycenter",
    4: "mars_barycenter",
    5: "jupiter_barycenter",
    6: "saturn_barycenter",
    7: "uranus_barycenter",
    8: "neptune_barycenter",
    9: "pluto_barycenter",
    10: "sun",
    199: "mercury",
    299: "venus",
    301: "moon",
    399: "earth",
    499: "mars",
}


def get_latest_tls() -> Path:
    """Return the path to the newest .tls file in the LSK directory."""
    tls_files = sorted(LSK_DIR.glob("*.tls"))
    if not tls_files:
        sys.exit(f"ERROR: No .tls files found in {LSK_DIR}")
    return tls_files[-1]  # lexicographic → naif0012 > naif0011


def friendly_name(body_id: int) -> str:
    """Human-readable, filesystem-safe name for a NAIF body ID."""
    if body_id in FRIENDLY_NAMES:
        return FRIENDLY_NAMES[body_id]
    try:
        return spice.bodc2n(body_id).lower().replace(" ", "_")
    except Exception:
        return f"body_{body_id}"


def convert_bsp(bsp_path: Path, tls_path: Path, step_seconds: int,
                frame: str, correction: str, observer: str) -> None:
    """Convert a single BSP file: extract all bodies to individual CSVs."""

    bsp_name = bsp_path.stem  # e.g. "de440s"
    out_dir = CSV_OUTPUT_DIR / bsp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load kernels
    spice.furnsh(str(tls_path))
    spice.furnsh(str(bsp_path))

    try:
        # Discover bodies
        ids = spice.stypes.SPICEINT_CELL(1000)
        spice.spkobj(str(bsp_path), ids)
        n_bodies = spice.card(ids)

        print(f"\n{'='*70}")
        print(f"BSP: {bsp_path.name}  ({n_bodies} bodies)")
        print(f"{'='*70}")

        for i in range(n_bodies):
            body_id = ids[i]
            name = friendly_name(body_id)

            # Get time coverage
            cover = spice.stypes.SPICEDOUBLE_CELL(200)
            spice.spkcov(str(bsp_path), body_id, cover)
            n_intervals = spice.wncard(cover)

            for j in range(n_intervals):
                et_start, et_end = spice.wnfetd(cover, j)
                utc_start = spice.et2utc(et_start, "C", 0)
                utc_end = spice.et2utc(et_end, "C", 0)

                # Generate sampling timestamps
                et_times = np.arange(et_start, et_end + step_seconds, step_seconds)

                records = []
                for et in et_times:
                    try:
                        state, lt = spice.spkezr(
                            str(body_id), et, frame, correction, observer
                        )
                        utc_str = spice.et2utc(et, "ISOC", 3)
                        records.append({
                            "utc_time": utc_str,
                            "et_seconds": et,
                            "x_km": state[0],
                            "y_km": state[1],
                            "z_km": state[2],
                            "vx_km_s": state[3],
                            "vy_km_s": state[4],
                            "vz_km_s": state[5],
                            "light_time_s": lt,
                        })
                    except Exception:
                        # Skip points where data is insufficient
                        continue

                if records:
                    csv_name = f"{name}_trajectory.csv"
                    csv_path = out_dir / csv_name
                    df = pd.DataFrame(records)
                    df.to_csv(csv_path, index=False)
                    print(f"  ✓ {name:<25} {len(df):>8,} rows  "
                          f"({utc_start} → {utc_end})  → {csv_name}")
                else:
                    print(f"  ✗ {name:<25} no data extracted")

    finally:
        spice.kclear()


def main():
    parser = argparse.ArgumentParser(
        description="Batch-convert NAIF BSP ephemeris files to CSV."
    )
    parser.add_argument(
        "--step", type=int, default=86400,
        help="Sampling interval in seconds (default: 86400 = 1 day)"
    )
    parser.add_argument(
        "--frame", type=str, default="J2000",
        help="Reference frame (default: J2000)"
    )
    parser.add_argument(
        "--correction", type=str, default="NONE",
        help="Aberration correction (default: NONE)"
    )
    parser.add_argument(
        "--observer", type=str, default="SSB",
        help="Observer body (default: SSB = Solar System Barycenter)"
    )
    parser.add_argument(
        "--bsp", type=str, default=None,
        help="Process only this BSP file (basename, e.g. 'de440s.bsp')"
    )
    args = parser.parse_args()

    # Find the latest TLS kernel
    tls_path = get_latest_tls()
    print(f"Using leapseconds kernel: {tls_path.name}")
    print(f"Sampling step: {args.step:,}s ({args.step/3600:.1f} hours)")
    print(f"Reference frame: {args.frame}")
    print(f"Observer: {args.observer}")

    # Collect BSP files
    if args.bsp:
        bsp_files = [KERNEL_SPK_DIR / args.bsp]
        if not bsp_files[0].exists():
            sys.exit(f"ERROR: BSP file not found: {bsp_files[0]}")
    else:
        bsp_files = sorted(KERNEL_SPK_DIR.glob("*.bsp"))

    if not bsp_files:
        sys.exit(f"ERROR: No BSP files found in {KERNEL_SPK_DIR}")

    print(f"\nFound {len(bsp_files)} BSP file(s) to process:")
    for f in bsp_files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  • {f.name} ({size_mb:.1f} MB)")

    t0 = time.time()
    for bsp_path in bsp_files:
        convert_bsp(bsp_path, tls_path, args.step, args.frame,
                    args.correction, args.observer)

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"All conversions complete in {elapsed:.1f}s")
    print(f"Output directory: {CSV_OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

