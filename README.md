# Kepler-16: Three-Body Orbital Dynamics Simulation

**Brendan Valenzuela | Computational Physics**

Numerical simulation of the Kepler-16 circumbinary system using Newtonian gravity and the velocity-Verlet integration method. The model evolves Kepler-16A, Kepler-16B and Kepler-16b from approximate published orbital elements in a barycentric reference frame.

## Results

![Trajectory and angular velocity](01_trajectories_and_angular_velocity.png)

![Conservation diagnostics](02_energy_and_angular_momentum.png)

![Timestep convergence](03_timestep_convergence.png)

The animation is saved as [MP4](05_orbital_animation.mp4). The results folder also includes a CSV of recorded states, compressed NumPy arrays in SI units, the convergence table, and a console log.

## Model

For each body, the acceleration is the sum of the gravitational contributions from the other two bodies. Positions and velocities are advanced by the velocity-Verlet (kick–drift–kick) method. Both the binary and planetary initial conditions use elliptical periapsis distances and vis-viva velocities. The system's initial total center-of-mass position and velocity are subtracted.

| Input parameter | Value |
|---|---:|
| Primary mass | 0.6897 solar masses |
| Secondary mass | 0.20255 solar masses |
| Planet mass | 0.333 Jupiter masses |
| Binary relative semimajor axis | 0.22431 AU |
| Planet semimajor axis | 0.7048 AU |
| Binary eccentricity | 0.15944 |
| Planet eccentricity | 0.0069 |
| Binary observed period | 41.07922 days |
| Planet observed period | 228.776 days |

Parameter source: [Doyle et al. (2011), Kepler-16: A Transiting Circumbinary Planet, Table 1](https://inspirehep.net/files/0125cc09340b2fdcabb49ee5e59d323c) and [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/overview/Kepler-16).

## Orbital Animation

![Kepler-16 Orbital Simulation](results/05_orbital_animation.gif)

## Run locally

Python 3.10 or newer recommended. Tested with Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8.

```bash
python -m pip install -r requirements.txt
python Kepler16_Simulation.py
```

FFmpeg is recommended for MP4 generation; otherwise the code uses Pillow to save a GIF. Alternatively, open and run the included Jupyter notebook (JupyterLab or Notebook must be installed). The script and notebook generate equivalent numeric results. Running the convergence study may take a minute or more.

## Limitations and interpretation

- This is an idealized coplanar Newtonian point-mass simulation, not a fit to an observed epoch or a prediction of transit times.
- The starting orbital phase is assumed (90 degrees relative to the binary periapsis). The planet is initialized using an approximate central binary mass, not a full published state vector. The predicted first azimuthal revolution therefore need not equal the measured period.
- The simulation runs for two *observed* planetary periods; it does not force the numerical trajectory to finish exactly two revolutions.
- Conservation diagnostics and timestep convergence test numerical consistency, not observational accuracy. Peak energy errors are estimated from recorded samples.
- The original [2025 project paper](docs/Original_Project_Paper_2025.pdf) describes the earlier circular-binary version and its results, not the updated notebook. It is preserved unchanged for historical context. Its quoted accuracy values should not be applied to this version.

## Files

- `Kepler16_Simulation.py` — executable Python script
- `Kepler16_Simulation.ipynb` — clean, runnable Jupyter notebook
- `results/` — regenerated figures, animation, CSV and NPZ data, run log
- `docs/` — original project paper
- `requirements.txt` — Python dependencies

## Numerical verification

| Diagnostic | Regenerated result |
|---|---:|
| Integration duration | 457.552 days |
| Main timestep | 3953.25 s |
| First simulated azimuthal revolution | 223.0068 days |
| Difference from observed period | 2.5217% |
| Maximum sampled relative energy error | 9.24021 × 10⁻⁶ |
| Maximum relative angular momentum error | 6.83 × 10⁻¹⁵ |
| Maximum normalized linear momentum change | 4.63 × 10⁻¹⁵ |
| Maximum system COM drift | 1.35 mm |
| Successive-halving position convergence order | 2.000, 2.000 |

An independent equal-mass, circular two-body test also recovered the expected second-order convergence (errors fell by a factor of approximately four upon halving the timestep). The pairwise force implementation was checked against the original notebook's acceleration calculation.
