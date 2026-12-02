# NAIF SPICE Kernel Repository

A curated collection of NASA/JPL NAIF planetary ephemeris (BSP/SPK) and
leapseconds (TLS/LSK) kernels, with tools to batch-convert them to CSV.

## Data Source

All kernel files are downloaded from NASA's Navigation and Ancillary
Information Facility (NAIF):

- **Planetary SPK**: https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/
- **Leapseconds**: https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/

## Folder Structure

```
spice_data/
├── kernels/
│   ├── lsk/                    # Leapseconds kernels
│   │   ├── naif0012.tls        # Latest
│   │   └── naif0011.tls
│   └── spk/
│       └── planets/            # Planetary ephemerides
│           ├── de405.bsp       # Classic, 1950–2050
│           ├── de430.bsp       # Full, 1550–2650
│           ├── de432s.bsp      # Short, 1950–2050
│           ├── de440s.bsp      # Short, 1849–2150
│           └── de442s.bsp      # Short, 1550–2650 (latest)
├── csv_output/                 # Generated trajectory CSVs
│   └── <ephemeris>/            # One subfolder per BSP
│       └── <body>_trajectory.csv
├── convert_all.py              # Batch conversion script
└── README.md
```

## Included Kernels

### Planetary Ephemerides (BSP/SPK)

| File | Size | Coverage | Description |
|------|------|----------|-------------|
| `de405.bsp` | ~11 MB | 1950–2050 | Classic JPL ephemeris, widely referenced in literature |
| `de430.bsp` | ~114 MB | 1550–2650 | High-accuracy, used by many missions |
| `de432s.bsp` | ~10 MB | 1950–2050 | Short version of DE432 |
| `de440s.bsp` | ~31 MB | 1849–2150 | Short version of DE440 (current JPL standard) |
| `de442s.bsp` | ~31 MB | 1550–2650 | Short version of DE442 (latest release, Feb 2025) |

### Leapseconds Kernels (TLS/LSK)

| File | Description |
|------|-------------|
| `naif0012.tls` | Current leapseconds kernel (through 2017-01-01) |
| `naif0011.tls` | Previous version |

### Bodies Available

Each planetary ephemeris contains state vectors for:

| NAIF ID | Body | Notes |
|---------|------|-------|
| 1 | Mercury Barycenter | |
| 2 | Venus Barycenter | |
| 3 | Earth-Moon Barycenter | |
| 4 | Mars Barycenter | |
| 5 | Jupiter Barycenter | |
| 6 | Saturn Barycenter | |
| 7 | Uranus Barycenter | |
| 8 | Neptune Barycenter | |
| 9 | Pluto Barycenter | |
| 10 | Sun | |
| 199 | Mercury (center) | Relative to Mercury Barycenter |
| 299 | Venus (center) | Relative to Venus Barycenter |
| 301 | Moon | Relative to Earth-Moon Barycenter |
| 399 | Earth (center) | Relative to Earth-Moon Barycenter |
| 499 | Mars (center) | Only in DE405 |

## Usage

### Requirements

```bash
pip install numpy pandas spiceypy
```

### Batch Convert All BSP Files

```bash
# Default: daily sampling, J2000 frame, relative to SSB
python convert_all.py

# Custom sampling (1-hour intervals)
python convert_all.py --step 3600

# Different reference frame
python convert_all.py --frame ECLIPJ2000

# Convert only one specific BSP
python convert_all.py --bsp de440s.bsp
```

### CSV Output Format

Each CSV contains the following columns:

| Column | Unit | Description |
|--------|------|-------------|
| `utc_time` | ISO 8601 | UTC timestamp |
| `et_seconds` | seconds | Ephemeris Time (TDB seconds past J2000 epoch) |
| `x_km` | km | X position |
| `y_km` | km | Y position |
| `z_km` | km | Z position |
| `vx_km_s` | km/s | X velocity |
| `vy_km_s` | km/s | Y velocity |
| `vz_km_s` | km/s | Z velocity |
| `light_time_s` | seconds | One-way light time from observer |

### Using Individual Kernels in Python

```python
import spiceypy as spice

# Load kernels
spice.furnsh("kernels/lsk/naif0012.tls")
spice.furnsh("kernels/spk/planets/de440s.bsp")

# Get Mars position at a specific time
et = spice.str2et("2026-01-01T00:00:00")
state, lt = spice.spkezr("MARS", et, "J2000", "NONE", "SSB")
print(f"Mars position: x={state[0]:.2f}, y={state[1]:.2f}, z={state[2]:.2f} km")

spice.kclear()
```

## References

- [NAIF SPICE Toolkit](https://naif.jpl.nasa.gov/naif/toolkit.html)
- [SpiceyPy Documentation](https://spiceypy.readthedocs.io/)
- [JPL Planetary Ephemeris](https://ssd.jpl.nasa.gov/planets/eph_export.html)
- [SPICE Tutorials](https://naif.jpl.nasa.gov/naif/tutorials.html)

