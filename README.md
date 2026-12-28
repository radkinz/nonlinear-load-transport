# How much does a sliding load change braking performance?

River Adkins · MIT · Spring 2026

A mobile base can follow its reference closely while the cargo moves against its stops. I built a MuJoCo comparison to measure both effects. I implemented the controllers, payload configuration and experiment scripts, then compared fixed and sliding models and varied mass and allowable travel.

Sliding mode looked much better than PD at first. When I checked, the gap came from the gains. A PD controller with matching gains tracked about as well.

## Original braking test

The runner generates XML from templates, sets a 20 kg load with ±0.15 m nominal travel and applies the same reference to each controller. Each log contains 7,500 samples over 15 seconds. The first four controllers were tuned separately. I added the last row later.

| Controller | Planar RMS error (m) | Peak absolute payload shift along base x (m) |
|---|---:|---:|
| PD | 0.25982 | 0.15307 |
| PD with payload position and velocity feedback | 0.21820 | 0.15413 |
| PD with bounded adaptive disturbance estimate | 0.23371 | 0.15371 |
| Sliding mode | 0.05352 | 0.15527 |
| PD with higher gains (`kp_pos=600`, `kd_pos=90`, 97 N limit) | 0.05119 | 0.15570 |

Sliding mode cut RMS error by about 79% relative to my first PD controller. PD with higher gains matched it, with force capped at about the peak sliding mode used (97 N). But I picked those PD gains on this same test, so I ran a fairer comparison.

## Same tuning for every controller

Each controller got the same 97 N limit per axis, the same objective (RMS tracking error), 400 simulations per search and the same ranges for `kp_pos` and `kd_pos`. I tuned on the 20 kg braking test above, then tested on other payload masses and trajectories. I repeated each search with five random seeds. I fixed this setup before looking at the results.

I also ran fixed gains on the same cases, without retuning. The last row is PD with the gains sliding mode has near zero error (`kp + λk/ε = 2530`, `kd + k/ε = 1020`). I added the fixed-gain rows after seeing the first results.

![RMS tracking error on held-out cases](results/fair_comparison.png)

Each cell shows RMS error in metres / peak payload shift in centimetres / mean force in newtons, averaged over the held-out masses. Tuned rows show the median of five searches.

| Controller | Braking, 0.8 m/s | Braking, 1.5 m/s | Slow straight line | S-curve |
|---|---:|---:|---:|---:|
| Tuned PD | 0.044 / 15.8 / 26 | 0.919 / 15.9 / 97 | 0.006 / 14.7 / 10 | 0.025 / 15.6 / 43 |
| Tuned payload-aware PD | 0.040 / 15.7 / 37 | 0.720 / 15.9 / 92 | 0.011 / 14.7 / 24 | 0.019 / 15.6 / 30 |
| Tuned adaptive PD | 0.044 / 15.8 / 26 | 0.919 / 15.9 / 97 | 0.006 / 14.8 / 10 | 0.025 / 15.6 / 43 |
| Tuned sliding mode | 0.044 / 15.8 / 23 | 0.932 / 15.9 / 96 | 0.006 / 14.8 / 10 | 0.024 / 15.6 / 42 |
| Original PD | 0.280 / 15.3 / 10 | 0.424 / 15.4 / 15 | 0.121 / 13.7 / 5 | 0.366 / 15.2 / 18 |
| Original payload-aware PD | 0.235 / 15.5 / 13 | 0.374 / 15.5 / 18 | 0.062 / 15.2 / 6 | 0.341 / 15.3 / 20 |
| Original adaptive PD | 0.253 / 15.3 / 11 | 0.387 / 15.4 / 16 | 0.106 / 13.7 / 5 | 0.330 / 15.2 / 19 |
| Original sliding mode | 0.065 / 15.6 / 14 | 0.270 / 15.8 / 26 | 0.003 / 14.7 / 4 | 0.022 / 15.4 / 18 |
| PD, 600/90 | 0.067 / 15.5 / 17 | 0.448 / 15.8 / 46 | 0.012 / 15.2 / 4 | 0.044 / 15.4 / 21 |
| PD, 2530/1020 | 0.060 / 15.6 / 14 | 0.271 / 15.8 / 27 | 0.003 / 14.6 / 4 | 0.019 / 15.4 / 19 |

What I take from this:

- **Tuned the same way, PD, adaptive PD and sliding mode were nearly tied.** On the tuning case they all reached about 0.033 m. In four of five searches, sliding mode's switching gain ended below 1.5 N, which leaves mostly PD. The fifth ended at 22 N with almost the same error.
- **Payload-aware PD did better in three of the four groups and worse on the slow straight line.** It also measures the payload's position and speed, which the others don't.
- **All four tuned controllers failed the faster braking test.** They pushed at or near the force limit for most of the run, with 0.7 to 0.9 m RMS error. Tuning on one easy case picked high position gains with little damping. This is a problem with my tuning test, so I wouldn't use these gains.
- **My original sliding mode gains held up better than PD at 600/90 in all four groups.** PD at 2530/1020 then did about as well as sliding mode, with similar force. That points to high gains with enough damping, not the sliding-mode law.
- **Peak shift doesn't separate the controllers.** In the braking and S-curve cases the averages were 15.2 to 15.9 cm. The payload was reaching its 15 cm stop, and the simulated stop gives slightly.

The force limit matters. At 150 N, tuned sliding mode beat tuned PD on the tuning case (0.015 m versus 0.018 m), the S-curve (0.007 m versus 0.011 m) and the slow straight line (0.001 m versus 0.003 m). It was slightly worse on fast braking (0.264 m versus 0.259 m). One of its five searches found no real advantage. Several gains ended at the edge of their search range at both limits, so wider ranges could change these numbers. Results are in [results/limit_150](results/limit_150).

## Limits

- This is simulation only, with perfect measurements, no delay and no motor dynamics. High gains look better here than they would on hardware.
- The payload slides only along the base's x axis. MuJoCo skips contact between the payload and the base it is attached to, so the friction values in the config do nothing. Joint damping and stiffness resist the slide.
- `base_mass` and `shelf_mass` add up to 11 kg, but the simulated base weighs 35.6 kg. The wheels, posts and lips have no set mass, so MuJoCo uses its default density.
- The references for braking and the straight line jump in velocity, so some error is unavoidable under a force limit.
- I scored the S-curve over its 8 seconds of motion. After that its reference position stops but its forward velocity doesn't.

## Reproduce from the repository root

Tested on macOS with Python 3.9.6. Use an isolated environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-plots.txt

# Original braking table
python scripts/run_controller_comparison.py
python metrics.py

# Same-budget comparison and chart
python scripts/run_fair_comparison.py
python scripts/plot_fair_comparison.py

# Same comparison at 150 N
python scripts/run_fair_comparison.py --force-limit 150 --out results/limit_150
```

Each same-budget run took about 90 seconds on a 15-core Mac. It rewrites the CSVs in results/, including the gains each search chose.

The columns printed by metrics.py follow the first table. The original runner replaces generated scenes and CSVs under logs/controller_comparison. To plot them, run `python scripts/plot_controller_comparison.py`. Figures go to plots/controller_comparison.

Other scripts in scripts/ cover fixed versus free loads, mass and mobility sweeps and stability tests. Run each run_* script before its corresponding plot script. Run sequentially because they share generated XML. Controller laws live in controllers/, reference profiles in trajectories/ and defaults in config/payload_config.py. Only the commands above were verified for this release.
