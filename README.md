# Low-thrust LEO → GEO transfer: convex QP vs. PINN vs. NLP

Fuel-optimal planar transfer of a 1000 kg spacecraft (1 N electric thruster,
Isp = 3000 s) from a 400 km circular LEO to GEO, solved three ways:

| Solver | Problem | Method |
|---|---|---|
| `solve_easy_qp.py` | **Easy** – linearized, discrete, convex | CVXPY QP (CLARABEL / OSQP) |
| `solve_hard_pinn.py` | **Hard** – nonlinear, continuous, fuel-optimal | Physics-informed neural network (PyTorch) |
| `solve_hard_nlp.py` | **Hard** – same problem as the PINN | Trapezoidal collocation + SLSQP (SciPy) |

`evaluate_and_plot.py` flies every solver's thrust profile through the **true
nonlinear dynamics** and produces the comparison table and report figures.

## Problem formulations

State `x = [r, θ, v_r, v_θ, m]`, control `u = [T_r, T_θ]`, polar equations of motion

```
ṙ = v_r     θ̇ = v_θ/r     v̇_r = T_r/m + v_θ²/r − μ/r²     v̇_θ = T_θ/m − v_r v_θ/r     ṁ = −‖T‖/(Isp g0)
```

**Easy (convex QP).** Linearize about a circular reference orbit r0 (mass fixed at m0),
discretize exactly with zero-order hold, and solve

```
min Σ_k (T_r,k² + T_θ,k²)   s.t.  x_{k+1} = A x_k + B u_k,  x_0, x_N fixed (θ_N free),  |T_r|,|T_θ| ≤ T_max
```

The linearized A matrix uses ∂v̇_r/∂r = **n²** (not 3n²), because the state holds the
tangential *velocity* perturbation Δv_θ; 3n² belongs to the Clohessy–Wiltshire form with
Δθ̇. `python data_config.py` checks A against a finite-difference Jacobian.

**Hard (nonlinear, fuel-optimal).** Minimize fuel `m(0) − m(t_f)` subject to the full
nonlinear ODEs, circular-orbit boundary conditions (θ(t_f) free), `‖T‖ ≤ T_max` and
`m ≥ m_dry` (500 kg).

- *PINN:* MLP `τ = t/t_f ↦ (states, controls)`, 4×128 tanh, float64, canonical units.
  Loss = `w_fuel·fuel + w_phys·L_ODE + w_BC·L_BC` with autograd ODE residuals at 2000
  collocation points; Adam (cosine LR) then L-BFGS. Outputs are positive by construction
  (r, v_θ, m > m_dry) and the thrust map guarantees ‖T‖ < T_max.
- *NLP:* 150 trapezoidal intervals, 1057 variables, analytic Jacobians, SLSQP.

Both start from the same physically consistent guess: a quasi-circular low-thrust spiral
whose thrust ramps up and down smoothly at each end (`Scenario.spiral_guess`).

## Scenarios (`data_config.py`)

| Name | Transfer | t_f | Notes |
|---|---|---|---|
| `leo_geo` | 6,778 km → 42,164 km | 120 days | the mission (~770 revolutions) |
| `close_test` | 7,000 km → 7,050 km | 1 day | small transfer where the linear model is accurate; use it to validate |

## Results – `leo_geo` (from `results/comparison_table_leo_geo.csv`)

| | Easy QP | Hard PINN | Hard NLP |
|---|---|---|---|
| Fuel (kg) | 87.5 * | 144.8 | 144.6 |
| Final radius error, true rollout (km) | −32,330 | 112 | −10 |
| Final velocity error, true rollout (m/s) | 3,289 | 3.9 | 0.5 |
| Max dynamics residual (mm/s²) | 574 | 0.027 | ~1e-11 |
| Solve time (s) | 0.1 | ~200 | ~8 |

\* Flying the Easy QP thrust through the real dynamics ends ~32,000 km short of GEO:
linearizing about one radius cannot describe a 6× change in radius, so its "fuel" is not
achievable. The Easy QP is exact for its own convex problem and is the benchmark for an
Easy PINN; on `close_test` it agrees with the nonlinear solvers to within metres.

Both Hard solvers converge to the same ~144.6 kg low-thrust spiral (Δv ≈ 4.59 km/s, equal
to the circular-speed difference). With weak physics weights (`--w-phys 1e3 --w-bc 1e3`) the
PINN reports ~140.5 kg, but its rollout misses GEO by ~3,400 km: the fuel term "bends" the
physics. Always judge PINN fuel numbers with the true-rollout columns.

## Results – `close_test` (validation)

| | Easy QP | Hard PINN | Hard NLP |
|---|---|---|---|
| Fuel (kg) | 0.911 | 0.910 | 0.911 |
| Final radius error, true rollout (m) | −9 | −41 | 0.6 |
| Final velocity error, true rollout (m/s) | 0.033 | 0.040 | 0.001 |
| Solve time (s) | 0.04 | ~200 | ~30 |

Where the linearization is valid, all three methods agree.

## Perturbations from real ephemerides (`perturbation_check.py`)

`ephemeris.py` loads the JPL DE440s Earth/Moon/Sun states in `data/csv_output/de440s/`,
forms geocentric Moon and Sun vectors with cubic Hermite interpolation, and gives the
perturbing accelerations (Moon, Sun, Earth J2) projected into the orbital plane. The J2000
x-y plane is Earth's equator, which is the GEO plane. The departure epoch is
`Scenario.epoch_utc` (default 2027-01-01 UTC), and the spacecraft starts on the J2000 +X axis.

Peak accelerations compared with the 1 mm/s² thrust: J2 is 12.5 mm/s² in LEO (purely
radial) and 0.008 mm/s² at GEO; the Moon is 0.001 (LEO) to 0.007 (GEO) mm/s²; the Sun is
0.0004 to 0.003 mm/s².

Rollouts under J2 start on the J2-corrected circular LEO orbit (5.5 m/s faster than the
two-body one), and the target is the J2-corrected circular GEO orbit.

**Two-body-optimal thrust flown through perturbed dynamics** (`perturbation_check.py`, `leo_geo`):

| Rollout | NLP r error | NLP v error | PINN r error | PINN v error |
|---|---|---|---|---|
| two-body | −10 km | 0.5 m/s | 112 km | 3.9 m/s |
| + J2 | 80 km | 2.8 m/s | 203 km | 7.2 m/s |
| + Moon | −10 km | 0.5 m/s | 113 km | 4.0 m/s |
| + Sun | −10 km | 0.5 m/s | 112 km | 3.9 m/s |
| Moon + Sun + J2 | 81 km | 2.9 m/s | 204 km | 7.3 m/s |

**Perturbation-aware optimization**: each solver is optimized with the perturbations and judged
under the same physics, un-averaged:

| | NLP, `--pert j2` | NLP, `--pert full` | PINN, `--pert j2` | PINN, `--pert full` |
|---|---|---|---|---|
| Fuel | 144.5 kg | 144.5 kg | 144.9 kg | 144.7 kg |
| Final radius error, true rollout | −10 km | −10 km | 328 km | 137 km |
| Final velocity error, true rollout | 0.8 m/s | 0.9 m/s | 11.7 m/s | 4.8 m/s |
| Solve time | 16 s | 17 s | 205 s | 228 s |

Including the perturbations in the optimization cuts the NLP's arrival error about 8×, back
to the accuracy it has in the ideal two-body world. The PINN is less consistent: with Moon + Sun + J2 it improves from 204 km to 137 km, but the J2-only run ends 328 km out, worse than flying its two-body solution under J2 (203 km). Its own trajectory meets the target to about 1 km in both runs, so the miss comes from the small leftover ODE residual (about 3% of the thrust acceleration in v_r) building up over 770 revolutions.
Fuel barely changes (about 0.1 kg).

In the optimizers, J2 is exact. The Moon and Sun are **orbit-averaged** (`Perturbations.averaged`):
their pull is averaged over one revolution at each time. The collocation grids sample only a
few points per orbit, so they cannot resolve the twice-per-revolution tidal oscillation; the
averaged term keeps the slowly varying part. The true-rollout check always uses the full,
un-averaged forces.

J2 dominates the in-plane error. The Moon and Sun change the final in-plane orbit by less
than 1 km because their pull averages out over ~770 revolutions. Their real effect on GEO
is out of plane (inclination drift of roughly 0.8°/year), which this 2D model cannot represent.

## Project structure

```
data_config.py        constants, canonical units, scenarios, dynamics, (A, B), spiral guess
solve_easy_qp.py      Easy Problem: convex QP baseline (CVXPY)
solve_hard_pinn.py    Hard Problem: PINN (PyTorch)
solve_hard_nlp.py     Hard Problem: collocation + SLSQP benchmark
evaluate_and_plot.py  nonlinear rollouts, comparison table, report figures
ephemeris.py          DE440s Moon/Sun interpolation + Moon/Sun/J2 perturbing accelerations
perturbation_check.py fly Hard solutions through perturbed dynamics
data/                 JPL DE440s kernels and Earth/Moon/Sun CSVs (see data/README.md)
app.py                Streamlit UI: run every solver, watch training, compare, run the tests
ui_theme.py           the app's look (black/red sci-fi theme, animated orbit header, plot template)
.streamlit/config.toml  Streamlit dark theme
tests/                pytest suite (physics, Jacobians, solvers, ephemeris; ~5 s)
make_submission.py    builds the submission ZIP (code, results, figures, data CSVs, report)
requirements.txt      pinned package versions
results/              *.npz / *.csv solver outputs, comparison_table_<case>.csv, PINN weights (.pt)
figures/<case>/       trajectory_2d.png, controls_and_mass.png, pinn_convergence.png, perturbation_effect.png
```

All outputs are named by scenario, e.g. `results/hard_pinn_leo_geo.npz`; perturbation-aware runs add
the mode (`results/hard_nlp_leo_geo_full.npz`, `figures/leo_geo_full/`).

## Testing and the interactive app

Run the automated checks (13 tests, about 5 seconds; DE440s tests skip if `data/` is missing):

```powershell
python -m pytest -q
```

Launch the interactive lab in your browser:

```powershell
streamlit run app.py
```

It opens at http://localhost:8501. Pick the scenario, transfer time, perturbations and
departure date in the sidebar, then use the tabs:

| Tab | What it does |
|---|---|
| 01 · Checks | Runs the pytest suite, the linearization self-check and the ephemeris check |
| 02 · Easy QP | Solves the convex QP (solver, discretization, N) and plots it against the true nonlinear rollout |
| 03 · Hard NLP | Runs the SLSQP collocation (N, initial guess, tolerance) |
| 04 · Hard PINN | Trains the PINN with a live progress bar and live loss curves (quick, default or custom budget and weights) |
| 05 · Compare | Flies every solver's thrust through the true dynamics and shows the comparison table and figures; one button runs the whole pipeline |
| 06 · Perturbations | Measures how much J2, the Moon and the Sun move the two-body-optimal solutions |
| 07 · Results | Browses every saved `.npz` result and downloads its CSV |

Every button runs the same command-line scripts as below, so results saved from the app and
from the terminal are interchangeable. Tip: start with the close-orbit test scenario, where
every solver finishes in under a minute.

## Running the pipeline

### Windows PowerShell

```powershell
cd "$HOME\Desktop\Optimization Project"
python -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned   # once, if activation is blocked
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python data_config.py                         # self-check of constants and linearization
python solve_easy_qp.py                       # both scenarios, ~1 s
python solve_hard_nlp.py --case leo_geo       # ~10 s
python solve_hard_pinn.py --case leo_geo      # ~3-4 min on a laptop CPU
python evaluate_and_plot.py --case leo_geo    # ~1 min (nonlinear rollouts)
python perturbation_check.py --case leo_geo   # ~1 min (Moon/Sun/J2 rollouts)

# perturbation-aware optimization (J2 + DE440s Moon and Sun), judged with the same physics
python solve_hard_nlp.py --case leo_geo --pert full
python solve_hard_pinn.py --case leo_geo --pert full
python evaluate_and_plot.py --case leo_geo --pert full
```

Repeat the last three commands with `--case close_test` for the validation scenario.

### macOS / Linux

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

then run the same `python ...` commands.

### Useful options

```
solve_easy_qp.py     --case {all,leo_geo,close_test} --solver {CLARABEL,OSQP} --method {zoh,euler} --N --tf-days
solve_hard_pinn.py   --pert {none,j2,full} --epoch 2027-01-01T00:00:00 --adam-steps 6000 --lbfgs-iters 300 --width 128 --depth 4 --M 2000 --w-fuel 1 --w-phys 1e5 --w-bc 1e5
solve_hard_nlp.py    --pert {none,j2,full} --epoch 2027-01-01T00:00:00 --N 150 --init {spiral,linear,easy_qp} --maxiter 500 --ftol 1e-7
evaluate_and_plot.py --pert {none,j2,full} --rk-method RK45 --rtol 1e-9 --dpi 300
```

## Limitations

- Both Hard solvers find the smooth spiral. With 120 days available, a true fuel optimum
  could save fuel with per-revolution perigee/apogee burn arcs (Hohmann Δv ≈ 3.9 km/s).
  Resolving ~770 revolutions of bang-bang control needs far more nodes than either method uses.
- The NLP's thrust is linear between nodes ~0.8 days apart; the rollout error (~10 km)
  is the price of that coarse grid.
- The PINN's residual (~3% of max thrust acceleration at worst) accumulates over 120 days
  to ~100 km of rollout error.
