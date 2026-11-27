"""Run in the simulator environment; no torch/transformers imports here.

Experimental SIMULATION adapter: interpret XYZ deltas in robot-base/world axes,
and left-compose RPY delta rotations. This is an explicit adapter convention,
not a calibrated mapping from BridgeData to Kinova. Gripper is logged only.
"""
import argparse
import base64
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


# Supports: python .\vla_model\run_vla_sim.py, from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def request_json(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenVLA HTTP {exc.code}: {detail}") from exc


def query_model(url, image, instruction):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result = request_json(url.rstrip("/") + "/predict", {
        "image_png": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "instruction": instruction,
    })
    action = np.asarray(result["action"], dtype=float)
    if action.shape != (7,) or not np.all(np.isfinite(action)):
        raise ValueError("Expected seven finite action values")
    return action


def limit_norm(vector, limit):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    return vector.copy() if length <= limit else vector * (limit / length)


def make_target(pin, current, action, translation_limit, rotation_limit):
    # Translation in world axes; rotation = Rz(dyaw) Ry(dpitch) Rx(droll).
    delta_xyz = limit_norm(action[:3], translation_limit)
    delta_rotation = pin.rpy.rpyToMatrix(*action[3:6])
    rotation_vector = pin.log3(delta_rotation)
    rotation_vector = limit_norm(rotation_vector, rotation_limit)
    target_rotation = pin.exp3(rotation_vector) @ current.rotation
    target_xyz = current.translation + delta_xyz
    target_pose = np.r_[target_xyz, pin.rpy.matrixToRpy(target_rotation)]
    return target_pose, delta_xyz, rotation_vector


def drive_action(sim, pin, tracker, action, move_seconds, translation_limit, rotation_limit):
    pin.framesForwardKinematics(sim.model, sim.data, sim.q)
    current = sim.data.oMf[sim.tip_frame].copy()
    target_pose, delta_xyz, rotation_vector = make_target(
        pin, current, action, translation_limit, rotation_limit,
    )
    # Uses the CURRENT tool pose, not the simulator's home pose.
    q_goal = sim.kinematics(target_pose, method="invk", q_init=sim.q.copy())
    old_sim_time = sim.sim_time
    sim.sim_time = move_seconds
    try:
        # Importantly, evaluate the trajectory reference at the controller rate.
        profile_duration = tracker(
            sim, q_target=q_goal, duration=move_seconds,
            profile_dt=sim.dt, real_time=False,
        )
    finally:
        sim.sim_time = old_sim_time
    return {"target_pose_xyz_rpy": target_pose.tolist(),
            "delta_xyz_world_m": delta_xyz.tolist(),
            "delta_rotation_world_rotvec_rad": rotation_vector.tolist(),
            "target_joint_angles_rad": np.asarray(q_goal).tolist(),
            "profile_duration_s": float(profile_duration)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8008")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--move-seconds", type=float, default=1.0)
    parser.add_argument("--max-translation", type=float, default=0.01)
    parser.add_argument("--max-rotation", type=float, default=0.05)
    args = parser.parse_args()
    if args.steps < 1 or any(not np.isfinite(x) or x <= 0 for x in (
        args.move_seconds, args.max_translation, args.max_rotation,
    )):
        parser.error("Steps and movement settings must be positive and finite")
    dt = 0.001
    if abs(round(args.move_seconds / dt) * dt - args.move_seconds) > 1e-9:
        parser.error("--move-seconds must be a whole multiple of 0.001")

    health = request_json(args.server.rstrip("/") + "/health", timeout=10)
    print("OpenVLA server:", health, flush=True)

    # These imports happen only in your simulator's Conda environment.
    import pinocchio as pin
    from sim.main_sim import kinnova_simulator, tracking_profile_controller

    sim = kinnova_simulator(
        init_config="HOME_POSITION", policy="computed_torque_joint",
        step_time=dt, sim_time=args.move_seconds, safety_on=False,
    )
    viewer = sim.meshcat_viz.viewer
    if not callable(getattr(viewer, "get_image", None)):
        raise RuntimeError("This Meshcat version needs Visualizer.get_image() support")
    print("Open exactly one Meshcat tab:", viewer.url())
    print("Keep the full workspace visible and the camera fixed.")
    print("Simulation only: bounded arm moves, no collision guarantee, gripper not actuated.")
    print("Inference pauses simulation time. This is a step-and-observe experiment, not a 5 Hz loop.")
    input("When the scene is rendered in the browser, press Enter to start... ")

    run_dir = PROJECT_ROOT / "logs" / ("vla_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = vars(args) | {"server_metadata": health,
        "action_convention": "world XYZ; left-composed RzRyRx delta; bounded",
        "gripper_actuated": False, "physics_step_s": dt,
        "purpose": "unvalidated model rollout; NOT expert training demonstrations"}
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    simulated_time = 0.0
    try:
        with (run_dir / "actions.jsonl").open("w", encoding="utf-8") as log:
            for index in range(args.steps):
                record = {"step": index, "simulation_time_s": simulated_time,
                          "status": "started", "q_before": sim.q.tolist(),
                          "v_before": sim.v.tolist()}
                try:
                    # Synchronous capture from the browser. The simulator stays at
                    # this state while capture and inference run; no wall-clock matching.
                    sim.meshcat_viz.display(sim.q)
                    image = viewer.get_image()
                    if not isinstance(image, Image.Image):
                        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
                    image = image.convert("RGB")
                    image.thumbnail((640, 640))
                    image_file = f"frame_{index:04d}.png"
                    image.save(run_dir / image_file)
                    record["image"] = image_file
                    started = time.perf_counter()
                    action = query_model(args.server, image, args.instruction)
                    record.update(raw_action=action.tolist(),
                                  inference_wall_seconds=time.perf_counter() - started,
                                  predicted_gripper=float(action[6]))
                    print(f"Step {index + 1}/{args.steps}: {action}", flush=True)
                    record.update(drive_action(
                        sim, pin, tracking_profile_controller, action,
                        args.move_seconds, args.max_translation, args.max_rotation,
                    ))
                    record["status"] = "executed"
                    simulated_time += args.move_seconds
                except BaseException as exc:
                    record.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
                    raise
                finally:
                    record.update(q_after=sim.q.tolist(), v_after=sim.v.tolist())
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                sim.meshcat_viz.display(sim.q)
            final_image = viewer.get_image()
            if not isinstance(final_image, Image.Image):
                final_image = Image.fromarray(np.asarray(final_image, dtype=np.uint8))
            final_image.convert("RGB").save(run_dir / "final_frame.png")
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        print("Images and action log:", run_dir)


if __name__ == "__main__":
    main()
