from pathlib import Path
import csv
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controllers.baseline_pd import BaselinePDController, wrap_angle
from controllers.payload_aware_pd import PayloadAwarePDController
from controllers.sliding_mode import SlidingModeController
from controllers.adaptive_pd import AdaptivePDController
from trajectories.aggressive_braking import AggressiveBrakingTrajectory
import copy
from config.payload_config import CONFIG
from utils.generate_payload_models import generate_all_models

LOG_DIR = ROOT / "logs" / "controller_comparison"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ROOT / "models" / "scene.xml"  # sliding payload model only


CONTROLLERS = [
    {
        "name": "baseline_pd",
        "controller_factory": lambda: BaselinePDController(
            kp_pos=40.0,
            kd_pos=35.0,
            kp_yaw=25.0,
            kd_yaw=6.0,
            max_force=150.0,
            max_torque=60.0,
        ),
        "requires_model": False,
    },

    {
        "name": "payload_aware_pd",
        "controller_factory": lambda: PayloadAwarePDController(
            kp_pos=38.0,
            kd_pos=34.0,
            kp_payload=55.0,
            kd_payload=20.0,
            kp_yaw=25.0,
            kd_yaw=6.0,
            max_force=150.0,
            max_torque=60.0,
        ),
        "requires_model": True,
    },

    {
        "name": "sliding_mode",
        "controller_factory": lambda: SlidingModeController(
            kp_pos=30.0,
            kd_pos=20.0,
            lambda_pos=2.5,
            k_robust=80.0,
            eps=0.08,
            kp_yaw=25.0,
            kd_yaw=6.0,
            max_force=150.0,
            max_torque=60.0,
        ),
        "requires_model": False,
    },

    {
        "name": "adaptive_pd",
        "controller_factory": lambda: AdaptivePDController(
            kp_pos=45.0,
            kd_pos=40.0,
            lambda_pos=3.0,
            gamma=2.0,
            sigma=8.0,
            max_disturbance_estimate=15.0,
            kp_yaw=25.0,
            kd_yaw=6.0,
            max_force=150.0,
            max_torque=60.0,
        ),
        "requires_model": False,
    },

    # Same PD law as baseline_pd with higher gains. The force limit is about
    # the peak force sliding mode used in this test.
    {
        "name": "tuned_pd",
        "controller_factory": lambda: BaselinePDController(
            kp_pos=600.0,
            kd_pos=90.0,
            kp_yaw=25.0,
            kd_yaw=6.0,
            max_force=97.0,
            max_torque=60.0,
        ),
        "requires_model": False,
    },
]


def get_body_id(model, body_name):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)

    if body_id == -1:
        raise ValueError(f"Body '{body_name}' not found.")

    return body_id


def get_payload_position_in_base_frame(data, base_body_id, payload_body_id):
    base_pos = data.xpos[base_body_id].copy()
    payload_pos = data.xpos[payload_body_id].copy()

    base_rot = data.xmat[base_body_id].reshape(3, 3)

    payload_rel_world = payload_pos - base_pos
    payload_rel_base = base_rot.T @ payload_rel_world

    return payload_rel_base


def compute_control(controller, requires_model, model, data, desired):
    if requires_model:
        return controller.compute_control(model, data, desired)

    return controller.compute_control(data, desired)


def run_single_controller(controller_entry):
    controller_name = controller_entry["name"]
    controller = controller_entry["controller_factory"]()

    if hasattr(controller, "reset"):
        controller.reset()

    log_path = LOG_DIR / f"{controller_name}.csv"

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    trajectory = AggressiveBrakingTrajectory(speed=0.8, brake_time=2.0)

    duration = 15.0
    steps = int(duration / model.opt.timestep)

    mujoco.mj_forward(model, data)

    base_body_id = get_body_id(model, "mobile_base")
    payload_body_id = get_body_id(model, "payload")

    base_pos0 = data.xpos[base_body_id].copy()
    payload_pos0 = data.xpos[payload_body_id].copy()

    payload_rel_world0 = payload_pos0 - base_pos0
    payload_distance0 = np.linalg.norm(payload_rel_world0)

    payload_rel_base0 = get_payload_position_in_base_frame(
        data, base_body_id, payload_body_id
    )

    rows = []

    for _ in range(steps):
        t = data.time

        desired = trajectory.get_desired_state(t)
        ctrl = compute_control(
            controller,
            controller_entry["requires_model"],
            model,
            data,
            desired,
        )

        data.ctrl[:] = ctrl
        data.xfrc_applied[:, :] = 0.0

        mujoco.mj_step(model, data)

        base_pos = data.xpos[base_body_id].copy()
        payload_pos = data.xpos[payload_body_id].copy()

        payload_rel_world = payload_pos - base_pos
        payload_disp_world = payload_rel_world - payload_rel_world0

        payload_distance = np.linalg.norm(payload_rel_world)
        payload_distance_change = payload_distance - payload_distance0

        payload_rel_base = get_payload_position_in_base_frame(
            data, base_body_id, payload_body_id
        )
        payload_disp_base = payload_rel_base - payload_rel_base0

        x, y, yaw = data.qpos[0], data.qpos[1], data.qpos[2]
        vx, vy, yaw_rate = data.qvel[0], data.qvel[1], data.qvel[2]

        x_error = desired["x"] - x
        y_error = desired["y"] - y

        tracking_error = np.sqrt(x_error**2 + y_error**2)
        yaw_error = wrap_angle(desired["yaw"] - yaw)

        ctrl_x = ctrl[0]
        ctrl_y = ctrl[1]
        ctrl_yaw = ctrl[2]

        control_effort = np.sqrt(ctrl_x**2 + ctrl_y**2)
        total_control_effort = np.sqrt(ctrl_x**2 + ctrl_y**2 + ctrl_yaw**2)

        ctrl_x_saturated = abs(ctrl_x) >= 119.0
        ctrl_y_saturated = abs(ctrl_y) >= 119.0

        d_hat_x = getattr(controller, "d_hat_x", 0.0)
        d_hat_y = getattr(controller, "d_hat_y", 0.0)

        rows.append({
            "controller": controller_name,
            "time": t,

            "base_x": x,
            "base_y": y,
            "base_yaw": yaw,
            "base_vx": vx,
            "base_vy": vy,
            "base_yaw_rate": yaw_rate,

            "payload_x": payload_pos[0],
            "payload_y": payload_pos[1],
            "payload_z": payload_pos[2],

            "payload_rel_world_x": payload_rel_world[0],
            "payload_rel_world_y": payload_rel_world[1],
            "payload_rel_world_z": payload_rel_world[2],

            "payload_disp_world_x": payload_disp_world[0],
            "payload_disp_world_y": payload_disp_world[1],
            "payload_disp_world_z": payload_disp_world[2],

            "payload_rel_base_x": payload_rel_base[0],
            "payload_rel_base_y": payload_rel_base[1],
            "payload_rel_base_z": payload_rel_base[2],

            "payload_disp_base_x": payload_disp_base[0],
            "payload_disp_base_y": payload_disp_base[1],
            "payload_disp_base_z": payload_disp_base[2],

            "payload_distance": payload_distance,
            "payload_distance_change": payload_distance_change,

            "x_des": desired["x"],
            "y_des": desired["y"],
            "yaw_des": desired["yaw"],

            "x_error": x_error,
            "y_error": y_error,
            "tracking_error": tracking_error,
            "yaw_error": yaw_error,

            "ctrl_x": ctrl_x,
            "ctrl_y": ctrl_y,
            "ctrl_yaw": ctrl_yaw,
            "control_effort": control_effort,
            "total_control_effort": total_control_effort,

            "ctrl_x_saturated": ctrl_x_saturated,
            "ctrl_y_saturated": ctrl_y_saturated,

            "d_hat_x": d_hat_x,
            "d_hat_y": d_hat_y,
        })

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {controller_name} log to: {log_path}")


def main():
    config = copy.deepcopy(CONFIG)

    config["payload_mass"] = 20.0
    config["slide_range_min"] = -0.15
    config["slide_range_max"] = 0.15

    generate_all_models(config)

    for controller_entry in CONTROLLERS:
        run_single_controller(controller_entry)


if __name__ == "__main__":
    main()