# How much does a sliding load change braking performance?

River Adkins · MIT · Spring 2026

A mobile base can follow its reference closely while the cargo moves against its stops. I built a MuJoCo comparison to measure both effects. I implemented the controllers, payload configuration and experiment scripts, then compared fixed and sliding models and varied mass and allowable travel.

## Aggressive braking

The runner generates XML from templates, sets a 20 kg load with ±0.15 m nominal travel and applies the same reference to four separately tuned controllers. Each log contains 7,500 samples over 15 seconds.

| Controller | Planar RMS error (m) | Peak absolute payload shift along base x (m) |
|---|---:|---:|
| PD | 0.25982 | 0.15307 |
| PD with payload position and velocity feedback | 0.21820 | 0.15413 |
| PD with bounded adaptive disturbance estimate | 0.23371 | 0.15371 |
| Sliding mode | 0.05352 | 0.15527 |

```mermaid
xychart-beta
    title "Planar RMS tracking error during braking"
    x-axis ["PD", "Payload-aware", "Adaptive", "Sliding mode"]
    y-axis "Metres" 0 --> 0.30
    bar [0.25982, 0.21820, 0.23371, 0.05352]
```

Sliding mode reduced RMS tracking error by about 79% relative to this PD baseline, but most of that gap came from tuning. In a later check on the same trajectory, a PD controller with higher gains (`kp_pos=600`, `kd_pos=90`) and force limited to 97 N, about the peak sliding mode used, reached 0.051 m RMS error versus 0.054 m for sliding mode. That run is not part of the included scripts.

Sliding mode also had the largest peak shift of the four controllers in the table. All four excursions slightly exceeded nominal travel in simulation. These are sample maxima relative to the initial payload offset, not guarantees about mechanical limits. One trajectory with different gains cannot establish robustness or hardware safety.

## Reproduce from the repository root

Tested on macOS with Python 3.9.6. Use an isolated environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_controller_comparison.py
python metrics.py
```

The runner replaces generated scenes and CSVs under logs/controller_comparison. The columns printed by metrics.py follow the table above. To plot, install requirements-plots.txt with pip and run `python scripts/plot_controller_comparison.py`. Figures go to plots/controller_comparison.

Other scripts in scripts/ cover fixed versus free loads, mass and mobility sweeps and stability tests. Run each run_* script before its corresponding plot script. Run sequentially because they share generated XML. Controller laws live in controllers/, reference profiles in trajectories/ and defaults in config/payload_config.py. Only the four-controller comparison and metric calculation were verified for this release.
