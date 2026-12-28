"""Tune every controller the same way, then test on cases not used for tuning.

Every controller gets the same force limit, objective, number of simulations
and range for the gains they share. Gains are chosen on one case: braking from
0.8 m/s with a 20 kg payload. The search is random, so it is repeated with
several seeds to show how much the result depends on luck.
"""
from multiprocessing import Pool
from pathlib import Path
import argparse
import csv
import os
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.payload_config import CONFIG
from controllers.adaptive_pd import AdaptivePDController
from controllers.baseline_pd import BaselinePDController
from controllers.payload_aware_pd import PayloadAwarePDController
from controllers.sliding_mode import SlidingModeController
from trajectories.aggressive_braking import AggressiveBrakingTrajectory
from trajectories.s_curve_lane_change import SCurveLaneChangeTrajectory
from trajectories.straight_line import StraightLineTrajectory

TEMPLATE = ROOT / "models" / "mobile_base_payload_free.xml"

# Yaw gains are not tuned. They match the original comparison.
FIXED = {"kp_yaw": 25.0, "kd_yaw": 6.0, "max_torque": 60.0}

# Search ranges, sampled on a log scale. Near zero error, sliding mode acts
# like PD with gains kp + lambda * k / eps and kd + k / eps. With the original
# settings that is 2530 and 1020, so the shared ranges go that high.
SHARED = {"kp_pos": (20.0, 3000.0), "kd_pos": (10.0, 1200.0)}
CONTROLLERS = {
    "pd": (BaselinePDController, SHARED),
    "payload_aware_pd": (PayloadAwarePDController, {
        **SHARED, "kp_payload": (1.0, 200.0), "kd_payload": (1.0, 200.0)}),
    "adaptive_pd": (AdaptivePDController, {
        **SHARED, "lambda_pos": (0.5, 10.0), "gamma": (0.1, 100.0),
        "sigma": (0.1, 10.0), "max_disturbance_estimate": (5.0, 97.0)}),
    "sliding_mode": (SlidingModeController, {
        **SHARED, "lambda_pos": (0.5, 10.0), "k_robust": (1.0, 97.0),
        "eps": (0.02, 1.0)}),
}

# name: (trajectory, seconds). The S-curve stops at 8 s because its reference
# keeps a nonzero forward velocity after its position stops there.
TRAJECTORIES = {
    "braking": (AggressiveBrakingTrajectory(speed=0.8, brake_time=2.0), 15.0),
    "fast_braking": (AggressiveBrakingTrajectory(), 15.0),
    "straight_line": (StraightLineTrajectory(), 15.0),
    "s_curve": (SCurveLaneChangeTrajectory(), 8.0),
}
MASSES = (10.0, 20.0, 30.0, 40.0)
TUNING_CASE = ("braking", 20.0)

_models = {}


def get_model(mass):
    if mass not in _models:
        config = {**CONFIG, "payload_mass": mass}
        xml = TEMPLATE.read_text().format(**config)
        _models[mass] = mujoco.MjModel.from_xml_string(xml)
    return _models[mass]


def simulate(name, gains, force_limit, trajectory_name, mass):
    model = get_model(mass)
    data = mujoco.MjData(model)
    trajectory, duration = TRAJECTORIES[trajectory_name]
    controller = CONTROLLERS[name][0](**gains, **FIXED, max_force=force_limit)
    payload = model.jnt_qposadr[model.joint("payload_slide_x").id]
    args = (model, data) if name == "payload_aware_pd" else (data,)

    steps = int(duration / model.opt.timestep)
    error, shift, force = np.empty(steps), np.empty(steps), np.empty(steps)
    for i in range(steps):
        desired = trajectory.get_desired_state(data.time)
        control = controller.compute_control(*args, desired)
        data.ctrl[:] = control
        mujoco.mj_step(model, data)
        error[i] = np.hypot(desired["x"] - data.qpos[0],
                            desired["y"] - data.qpos[1])
        shift[i] = abs(data.qpos[payload])
        force[i] = np.hypot(control[0], control[1])

    rms = float(np.sqrt(np.mean(error ** 2)))
    return {
        "rms_error_m": rms if np.isfinite(rms) else float("inf"),
        "peak_shift_m": float(shift.max()),
        "mean_force_n": float(force.mean()),
        "peak_force_n": float(force.max()),
    }


def tune(job):
    """Random search for half the budget, then smaller steps around the best."""
    name, seed, budget, force_limit = job
    ranges = CONTROLLERS[name][1]
    low, high = np.log(np.array(list(ranges.values()))).T
    rng = np.random.default_rng(seed)
    best_rms, best_point = float("inf"), None
    explore = budget // 2
    for i in range(budget):
        if i < explore or best_point is None:
            point = rng.random(len(low))
        else:
            step = 0.2 * 0.1 ** ((i - explore) / (budget - explore))
            point = np.clip(best_point + rng.normal(0, step, len(low)), 0, 1)
        gains = dict(zip(ranges, np.exp(low + point * (high - low)).tolist()))
        rms = simulate(name, gains, force_limit, *TUNING_CASE)["rms_error_m"]
        if rms < best_rms:
            best_rms, best_point, best_gains = rms, point, gains
    return name, seed, best_gains


def test(job):
    name, seed, gains, force_limit, trajectory, mass = job
    return {"controller": name, "seed": seed, "trajectory": trajectory,
            "payload_kg": mass,
            "used_for_tuning": (trajectory, mass) == TUNING_CASE,
            **simulate(name, gains, force_limit, trajectory, mass)}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.5f}" if isinstance(v, float) else v
                             for k, v in row.items()})


def summarize(rows, seeds):
    """Average the cases within each search, then give median [min, max]."""
    for title, tuning in (("Tuning case", True), ("Held-out cases", False)):
        print(f"\n{title}: median [min, max] over {seeds} searches")
        for name in CONTROLLERS:
            line = f"{name:18}"
            for key, digits in (("rms_error_m", 4), ("peak_shift_m", 4),
                                ("mean_force_n", 1), ("peak_force_n", 1)):
                values = [np.mean([r[key] for r in rows
                                   if r["controller"] == name
                                   and r["seed"] == seed
                                   and r["used_for_tuning"] == tuning])
                          for seed in range(seeds)]
                line += (f"  {key} {np.median(values):.{digits}f} "
                         f"[{min(values):.{digits}f}, {max(values):.{digits}f}]")
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=400,
                        help="simulations per controller per search")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--force-limit", type=float, default=97.0,
                        help="newtons per axis; 97 is about the peak sliding "
                             "mode used in the original comparison")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int,
                        default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with Pool(args.workers) as pool:
        tuned = pool.map(tune, [(name, seed, args.budget, args.force_limit)
                                for name in CONTROLLERS
                                for seed in range(args.seeds)], chunksize=1)
        rows = pool.map(test, [(name, seed, gains, args.force_limit, t, mass)
                               for name, seed, gains in tuned
                               for t in TRAJECTORIES for mass in MASSES])

    write_csv(args.out / "tuned_gains.csv",
              [{"controller": name, "seed": seed, "gain": gain, "value": value}
               for name, seed, gains in tuned for gain, value in gains.items()])
    write_csv(args.out / "fair_comparison.csv", rows)
    summarize(rows, args.seeds)


if __name__ == "__main__":
    main()
