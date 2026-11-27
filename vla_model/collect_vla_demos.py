"""Collect simulation-only reaching demonstrations; no OpenVLA server needed.

Copy beside run_vla_sim.py in vla_model/. Uses its existing drive_action().
Each label is the requested WORLD Cartesian increment, not measured motion.
The current adapter executes one slow trajectory per image/action pair.
"""
import argparse
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def teacher_action(position, ball, step_m, stop_distance, tolerance):
    offset = np.asarray(ball, dtype=float) - np.asarray(position, dtype=float)
    distance = float(np.linalg.norm(offset))
    remaining = distance - stop_distance
    if remaining <= tolerance:
        return None
    # End at a stand-off from the sphere centre; no gripper/object contact task.
    return np.r_[offset / distance * min(step_m, remaining), np.zeros(4)]


def pointing_error(rotation, position, ball, tool_axis):
    offset = np.asarray(ball, dtype=float) - position
    distance = float(np.linalg.norm(offset))
    if distance < 1e-9:
        raise ValueError("Cannot point at a target coincident with the tool origin")
    direction = offset / distance
    forward = rotation @ tool_axis
    return float(np.arctan2(np.linalg.norm(np.cross(forward, direction)),
                           np.clip(forward @ direction, -1.0, 1.0)))


def pointing_action(pin, position, rotation, ball, step_m, stop_distance,
                    tool_axis, rotation_step=0.05, pointing_tolerance=0.02):
    """Minimal swing toward the ball; no deliberately added roll about the ray.

    RPY labels encode the bounded WORLD delta rotation, not absolute tool RPY
    and not a rotation vector. The adapter left-composes Rz Ry Rx with the pose.
    """
    angle = pointing_error(rotation, position, ball, tool_axis)
    action = teacher_action(position, ball, step_m, stop_distance, 0.001)
    if action is None and angle <= pointing_tolerance:
        return None
    if action is None:
        action = np.zeros(7)
    # Turn in place while pointing away; progressively approach as alignment improves.
    action[:3] *= max(0.0, float(np.cos(angle)))
    if angle > pointing_tolerance:
        direction = (np.asarray(ball) - position)
        direction /= np.linalg.norm(direction)
        forward = rotation @ tool_axis
        axis = np.cross(forward, direction)
        if np.linalg.norm(axis) < 1e-8:
            # Exactly opposite: select a deterministic, tool-relative perpendicular.
            basis = np.eye(3)[int(np.argmin(np.abs(tool_axis)))]
            axis = rotation @ np.cross(tool_axis, basis)
        axis /= np.linalg.norm(axis)
        delta = pin.exp3(axis * min(angle, rotation_step))
        action[3:6] = pin.rpy.matrixToRpy(delta)
    return action


def resolve_tool_axis(sim, home_pose, requested):
    axes = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1],
            "neg-x": [-1, 0, 0], "neg-y": [0, -1, 0], "neg-z": [0, 0, -1]}
    if requested != "auto":
        return np.array(axes[requested], dtype=float), "explicit tool-frame axis"
    flange_id = getattr(sim, "tip_frame_flange", None)
    if flange_id is None:
        flange_id = sim.model.getFrameId("end_effector_link")
    if flange_id >= len(sim.model.frames):
        raise ValueError("No flange frame; specify --tool-forward-axis explicitly")
    offset = home_pose.translation - sim.data.oMf[flange_id].translation
    axis = home_pose.rotation.T @ offset
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("Flange and tool origins coincide; specify --tool-forward-axis")
    # This is a geometric inference. Verify its direction in a short pilot.
    return axis / np.linalg.norm(axis), "inferred flange-to-tool direction in tool coordinates"


def box_bounds(lower, upper):
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.shape != (3,) or upper.shape != (3,)
            or not np.all(np.isfinite(np.r_[lower, upper])) or np.any(upper <= lower)):
        raise ValueError("Box min/max must be finite XYZ values with max > min on every axis")
    return lower, upper


def preflight_path(sim, pin, initial_q, home_pose, ball, step_m, stop_distance, max_steps,
                   tool_axis=None, rotation_step=0.05, pointing_tolerance=0.02):
    """Check IK at every nominal Cartesian endpoint without advancing simulation.

    This is NOT collision checking, dynamic validation, or proof that the
    real tracking state will follow exactly the same IK branch.
    """
    distance = float(np.linalg.norm(np.asarray(ball) - home_pose.translation))
    if distance <= stop_distance + 0.002:
        return False, "target too close to initial tool position", 0
    if math_ceil_steps(distance - stop_distance, step_m) > max_steps:
        return False, "approach exceeds max-steps", 0
    q = initial_q.copy()
    position = home_pose.translation.copy()
    rotation = home_pose.rotation.copy()
    fk_data = sim.model.createData()
    checked = 0
    for _ in range(max_steps):
        action = (teacher_action(position, ball, step_m, stop_distance, 0.001)
                  if tool_axis is None else pointing_action(
                      pin, position, rotation, ball, step_m, stop_distance,
                      tool_axis, rotation_step, pointing_tolerance))
        if action is None:
            return True, "IK endpoint checks passed", checked
        target_xyz = position + action[:3]
        target_rotation = (rotation if tool_axis is None else
                           pin.rpy.rpyToMatrix(*action[3:6]) @ rotation)
        target = np.r_[target_xyz, pin.rpy.matrixToRpy(target_rotation)]
        try:
            angles = sim.kinematics(target, method="invk", q_init=q.copy())
        except RuntimeError as exc:
            if "inverse kinematics" not in str(exc).lower():
                raise  # Do not hide unrelated simulator/programming errors.
            return False, str(exc), checked
        angles = np.asarray(angles, dtype=float)
        if angles.shape != (sim.model.nv,) or not np.all(np.isfinite(angles)):
            return False, "invalid IK output", checked
        q = pin.integrate(sim.model, pin.neutral(sim.model), angles)
        if (np.any(q < sim.model.lowerPositionLimit - 1e-6)
                or np.any(q > sim.model.upperPositionLimit + 1e-6)):
            return False, "IK configuration outside joint limits", checked
        pin.framesForwardKinematics(sim.model, fk_data, q)
        achieved = fk_data.oMf[sim.tip_frame]
        if (np.linalg.norm(achieved.translation - target_xyz) > 0.002
                or np.linalg.norm(pin.log3(achieved.rotation @ target_rotation.T)) > 0.02):
            return False, "IK endpoint pose residual too large", checked
        position = target_xyz
        rotation = target_rotation
        checked += 1
    reached = np.linalg.norm(np.asarray(ball) - position) <= stop_distance + 0.001
    if tool_axis is not None:
        reached = reached and pointing_error(rotation, position, ball, tool_axis) <= pointing_tolerance
    return bool(reached), "IK endpoint checks passed" if reached else "max-steps reached", checked


def math_ceil_steps(distance, step_m):
    return int(np.ceil(max(0.0, distance - 0.001) / step_m))


def reset_sim(sim, q, v):
    sim.q, sim.v = q.copy(), v.copy()
    sim.goal_acc = None
    if hasattr(sim, "integral_acc"):
        sim.integral_acc.fill(0.0)
    if hasattr(sim, "ct_pid"):
        sim.ct_pid.reset()
    if hasattr(sim, "tau"):
        sim.tau = np.zeros(sim.model.nv)
    sim.meshcat_viz.display(sim.q)


def motion_quality(before, after, action, ball, rotation_error, speed,
                   position_tolerance=0.002, rotation_tolerance=0.02,
                   speed_tolerance=0.01):
    actual = np.asarray(after) - np.asarray(before)
    error = float(np.linalg.norm(actual - np.asarray(action[:3])))
    reduction = float(np.linalg.norm(np.asarray(ball) - before)
                      - np.linalg.norm(np.asarray(ball) - after))
    passed = (np.isfinite(error + rotation_error + speed + reduction)
              and error <= position_tolerance
              and rotation_error <= rotation_tolerance
              and speed <= speed_tolerance
              and reduction >= 0.5 * np.linalg.norm(action[:3]) - position_tolerance)
    return dict(passed=bool(passed), endpoint_error_m=error,
                orientation_tracking_error_rad=float(rotation_error),
                final_joint_speed_norm_rad_s=float(speed),
                distance_reduction_m=reduction,
                actual_delta_world_m=actual.tolist())


def choose_camera_mode(viewer, requested):
    supported = all(callable(getattr(viewer, name, None))
                    for name in ("set_cam_pos", "set_cam_target"))
    if requested == "fixed" and not supported:
        raise RuntimeError("This Meshcat lacks camera helpers; use --camera-mode manual")
    return ("fixed" if supported else "manual") if requested == "auto" else requested


def set_camera(viewer, position, target, mode):
    if mode == "fixed":
        viewer.set_cam_pos(position)
        viewer.set_cam_target(target)


def capture(sim, path, camera_position, camera_target, camera_mode="fixed"):
    viewer = sim.meshcat_viz.viewer
    sim.meshcat_viz.display(sim.q)
    set_camera(viewer, camera_position, camera_target, camera_mode)
    # Older Meshcat releases expose get_image() without width/height arguments.
    # Inspect first, so an internal capture TypeError is not swallowed/retried.
    try:
        inspect.signature(viewer.get_image).bind(640, 480)
        sized_capture = True
    except (TypeError, ValueError):
        sized_capture = False
    image = viewer.get_image(640, 480) if sized_capture else viewer.get_image()
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    image = image.convert("RGB")
    # Preserve the whole viewport and its aspect ratio; pad rather than stretch.
    image = ImageOps.pad(image, (640, 480), color=(0, 0, 0))
    image.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--policy", choices=["computed_torque_joint", "computed_torque_pid_joint"],
                   default="computed_torque_pid_joint")
    p.add_argument("--ball", nargs=3, type=float, default=[0.45305, 0.12599, 0.44209])
    p.add_argument("--jitter", nargs=3, type=float, default=[0.04, 0.04, 0.03],
                   help="Uniform +/- XYZ displacement around --ball, metres")
    p.add_argument("--ball-min", nargs=3, type=float,
                   help="Absolute WORLD XYZ lower bounds for sphere centre; use with --ball-max")
    p.add_argument("--ball-max", nargs=3, type=float,
                   help="Absolute WORLD XYZ upper bounds; overrides ball/jitter and enables path IK checks")
    p.add_argument("--max-target-attempts", type=int, default=100,
                   help="Maximum sampled candidates per episode when using box bounds")
    p.add_argument("--sphere-radius", type=float, default=0.03)
    p.add_argument("--stop-distance", type=float, default=0.08,
                   help="Tool-frame distance from sphere CENTRE, metres")
    p.add_argument("--step-m", type=float, default=0.01)
    p.add_argument("--move-seconds", type=float, default=5.0)
    p.add_argument("--max-steps", type=int, default=35)
    p.add_argument("--orientation-mode", choices=["fixed", "point-at-ball"], default="fixed")
    p.add_argument("--tool-forward-axis", choices=["auto", "x", "y", "z", "neg-x", "neg-y", "neg-z"],
                   default="auto", help="Axis pointing out of the fingers in the TOOL frame; auto infers flange-to-tool")
    p.add_argument("--rotation-step-rad", type=float, default=0.05,
                   help="Maximum geodesic rotation per action; match run_vla_sim --max-rotation")
    p.add_argument("--pointing-tolerance-rad", type=float, default=0.02)
    p.add_argument("--camera-position", nargs=3, type=float, default=[1.2, -1.0, 0.9])
    p.add_argument("--camera-target", nargs=3, type=float, default=[0.35, 0.0, 0.35])
    p.add_argument("--camera-mode", choices=["auto", "fixed", "manual"], default="auto",
                   help="auto uses camera helpers if available, otherwise the manually selected browser view")
    p.add_argument("--instruction", default=None)
    p.add_argument("--output", type=Path)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.instruction is None:
        args.instruction = ("move the gripper toward the red sphere while pointing the tool toward its center"
                            if args.orientation_mode == "point-at-ball" else
                            "move the gripper toward the red sphere")
    bounds = None
    if (args.ball_min is None) != (args.ball_max is None):
        p.error("Specify both --ball-min and --ball-max")
    if args.ball_min is not None:
        try:
            bounds = box_bounds(args.ball_min, args.ball_max)
        except ValueError as exc:
            p.error(str(exc))
    numeric = (args.ball + args.jitter + args.camera_position + args.camera_target
               + [args.sphere_radius, args.stop_distance, args.step_m, args.move_seconds,
                  args.rotation_step_rad, args.pointing_tolerance_rad])
    if not np.all(np.isfinite(numeric)) or any(x < 0 for x in args.jitter):
        p.error("Numeric settings must be finite and jitter nonnegative")
    if (args.episodes < 1 or args.max_steps < 1 or args.seed < 0 or args.max_target_attempts < 1
            or min(args.sphere_radius, args.step_m, args.move_seconds) <= 0
            or args.stop_distance <= args.sphere_radius + 0.01
            or args.step_m <= 0.001 or not args.instruction.strip()):
        p.error("Invalid counts, dimensions, seed, or instruction; stop-distance must exceed radius + 0.01")
    if not (0 < args.pointing_tolerance_rad < args.rotation_step_rad <= 0.2):
        p.error("Require 0 < pointing-tolerance-rad < rotation-step-rad <= 0.2")
    if abs(round(args.move_seconds / 0.001) * 0.001 - args.move_seconds) > 1e-9:
        p.error("move-seconds must be a multiple of 0.001")

    import pinocchio as pin
    import meshcat.geometry as geometry
    from sim.main_sim import kinnova_simulator, tracking_profile_controller
    from vla_model.run_vla_sim import drive_action

    sim = kinnova_simulator(init_config="HOME_POSITION", policy=args.policy,
                           step_time=0.001, sim_time=args.move_seconds, safety_on=False)
    viewer = sim.meshcat_viz.viewer
    if not callable(getattr(viewer, "get_image", None)):
        raise RuntimeError("This collector needs Meshcat Visualizer.get_image()")
    requested_camera_mode = args.camera_mode
    args.camera_mode = choose_camera_mode(viewer, args.camera_mode)
    initial_q, initial_v = sim.q.copy(), sim.v.copy()

    def pose():
        pin.framesForwardKinematics(sim.model, sim.data, sim.q)
        return sim.data.oMf[sim.tip_frame].copy()

    home_pose = pose()
    tool_axis, axis_source = (None, "unused")
    if args.orientation_mode == "point-at-ball":
        tool_axis, axis_source = resolve_tool_axis(sim, home_pose, args.tool_forward_axis)
        print("Tool forward axis (local):", tool_axis, "--", axis_source)
        print("Verify this points out between the fingers in a short pilot.")
    # Remove the constructor's old obstacle visuals to avoid two red targets.
    # The obstacle/safety model is unused here: safety_on=False, visual target only.
    viewer.delete()
    sim.meshcat_viz.loadViewerModel()
    sim.meshcat_viz.display(sim.q)
    marker = viewer["vla_demo_target"]
    marker.set_object(geometry.Sphere(args.sphere_radius),
                      geometry.MeshLambertMaterial(color=0xFF0000))

    def place_ball(ball):
        transform = np.eye(4)
        transform[:3, 3] = ball
        marker.set_transform(transform)

    output = args.output or PROJECT_ROOT / "datasets" / (
        "kinova_reach_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    args_dict = vars(args).copy()
    args_dict["output"] = str(output)
    rng = np.random.default_rng(args.seed)
    # Split at the episode level, using a separate RNG so splits do not alter goals.
    indices = np.random.default_rng(args.seed + 1).permutation(args.episodes)
    count_val = max(1, round(args.episodes * 0.2)) if args.episodes > 1 else 0
    validation = set(indices[:count_val].tolist())
    manifest = dict(schema=("kinova_reach_raw_v2" if tool_axis is not None else "kinova_reach_raw_v1"), settings=args_dict,
                    instruction=args.instruction, physics_dt_s=sim.dt,
                    action_duration_s=args.move_seconds,
                    action_order=["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"],
                    action_units=["m", "m", "m", "rad", "rad", "rad", "unused"],
                    action_frame="world XYZ; left-composed RzRyRx rotation increment",
                    label_semantics="requested command BEFORE execution; not measured displacement",
                    image_size=[640, 480], gripper_actuated=False, gripper_label=0.0,
                    camera_mode_requested=requested_camera_mode,
                    camera_pose_known=(args.camera_mode == "fixed"),
                    image_preprocessing="RGB; aspect-preserving pad to 640x480, black border",
                    task="reach to stand-off; no contact/grasp/collision validation",
                    orientation_mode=args.orientation_mode,
                    tool_forward_axis_local=None if tool_axis is None else tool_axis.tolist(),
                    tool_forward_axis_source=axis_source,
                    orientation_rule=("minimal swing toward ball, no added roll; approach scaled by max(0, cos(pointing error))"
                                      if tool_axis is not None else "hold initial tool orientation"),
                    initial_q=initial_q.tolist(), initial_v=initial_v.tolist(),
                    home_tool_xyz_m=home_pose.translation.tolist(),
                    target_sampling=("uniform box then reject IK-infeasible paths" if bounds is not None else
                                     "centre plus uniform jitter" + (" then reject IK-infeasible paths" if tool_axis is not None else "")),
                    target_sampling_attempts=0, rejected_target_candidates=0,
                    tool_frame=sim.model.frames[sim.tip_frame].name,
                    episodes=[], review_required=True, complete=False)
    for label, path in (("main_sim", PROJECT_ROOT / "sim/main_sim.py"),
                        ("adapter", PROJECT_ROOT / "vla_model/run_vla_sim.py"),
                        ("collector", Path(__file__))):
        manifest[label + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(output / "dataset.json", manifest)
    preview_ball = (bounds[0] + bounds[1]) / 2 if bounds is not None else np.asarray(args.ball)
    place_ball(preview_ball)
    set_camera(viewer, args.camera_position, args.camera_target, args.camera_mode)
    print("\nOpen exactly one Meshcat tab:", viewer.url())
    print("Simulation teacher only; no VLA server required. No hardware commands.")
    print("The red sphere is a visual target; no contact or collision checks are performed.")
    if bounds is not None:
        print("Sphere-centre world bounds:", bounds[0], "to", bounds[1])
        print("Initial tool position:", home_pose.translation)
        print("Candidate paths are IK-checked before recording; accepted targets are a subset of the box.")
        print("Frame the WHOLE box in the camera. Starting pose remains HOME for each episode.")
    print("Camera mode:", args.camera_mode)
    print("Orientation mode:", args.orientation_mode)
    if args.camera_mode == "manual":
        print("Set the browser view now so the robot, gripper and target are visible.")
        print("Then leave camera, browser size and zoom unchanged throughout this dataset.")
        print("Camera-position/target arguments are ignored in manual mode; actual pose is not recorded.")
    else:
        print("Keep the browser open. Do not orbit/pan: camera is reset before every capture.")
    print("Output:", output)
    input("Wait for the robot and sphere to finish rendering, then press Enter... ")
    capture(sim, output / "preview.png", args.camera_position, args.camera_target, args.camera_mode)
    print("Inspect preview.png: the robot, gripper, and red sphere should be visible.")
    input("Press Enter to collect, or Ctrl+C to stop and adjust the camera arguments... ")

    try:
        for episode_id in range(args.episodes):
            preflight = None
            if bounds is None and tool_axis is None:
                ball = np.asarray(args.ball) + rng.uniform(-np.asarray(args.jitter), np.asarray(args.jitter))
            else:
                print(f"Checking candidate targets for episode {episode_id + 1}...", flush=True)
                reset_sim(sim, initial_q, initial_v)
                for attempt in range(1, args.max_target_attempts + 1):
                    ball = (rng.uniform(bounds[0], bounds[1]) if bounds is not None else
                            np.asarray(args.ball) + rng.uniform(-np.asarray(args.jitter), np.asarray(args.jitter)))
                    accepted, reason, checked = preflight_path(
                        sim, pin, initial_q, home_pose, ball,
                        args.step_m, args.stop_distance, args.max_steps,
                        tool_axis, args.rotation_step_rad, args.pointing_tolerance_rad)
                    manifest["target_sampling_attempts"] += 1
                    preflight = dict(accepted=accepted, reason=reason, checked_endpoints=checked,
                                     attempt=attempt, episode_id=episode_id, ball_world_m=ball.tolist())
                    with (output / "target_sampling.jsonl").open("a", encoding="utf-8") as attempts_log:
                        attempts_log.write(json.dumps(preflight, allow_nan=False) + "\n")
                    if accepted:
                        break
                    manifest["rejected_target_candidates"] += 1
                    print(f"  skipped candidate {attempt}: {reason}", flush=True)
                else:
                    raise RuntimeError("No valid candidate found within max-target-attempts; inspect target_sampling.jsonl")
            reset_sim(sim, initial_q, initial_v)
            place_ball(ball)
            ep = output / f"episode_{episode_id:04d}"
            ep.mkdir()
            summary = dict(episode_id=episode_id, directory=ep.name,
                           split="validation" if episode_id in validation else "train",
                           ball_world_m=ball.tolist(), status="collecting", samples=0,
                           preflight=preflight,
                           reviewed=False, success=False)
            manifest["episodes"].append(summary)
            save_json(ep / "episode.json", summary)
            save_json(output / "dataset.json", manifest)
            print(f"Episode {episode_id + 1}/{args.episodes}: ball={np.round(ball, 4)}", flush=True)
            try:
                initial_distance = float(np.linalg.norm(ball - home_pose.translation))
                if initial_distance <= args.stop_distance + 0.002:
                    raise RuntimeError("Target too close to HOME; change ball/jitter/stop-distance")
                with (ep / "steps.jsonl").open("w", encoding="utf-8") as log:
                    for step in range(args.max_steps):
                        before = pose()
                        action = (teacher_action(before.translation, ball, args.step_m,
                                                 args.stop_distance, 0.001) if tool_axis is None else
                                  pointing_action(pin, before.translation, before.rotation, ball,
                                                  args.step_m, args.stop_distance, tool_axis,
                                                  args.rotation_step_rad, args.pointing_tolerance_rad))
                        if action is None:
                            break
                        observation = f"frame_{step:04d}.png"
                        digest = capture(sim, ep / observation,
                                         args.camera_position, args.camera_target, args.camera_mode)
                        record = dict(step=step, simulation_time_s=step * args.move_seconds,
                                      image=observation, image_sha256=digest,
                                      instruction=args.instruction, action=action.tolist(),
                                      action_duration_s=args.move_seconds,
                                      q_before=sim.q.tolist(), v_before=sim.v.tolist(),
                                      tool_pose_before=before.homogeneous.tolist(), status="started")
                        try:
                            record["adapter"] = drive_action(
                                sim, pin, tracking_profile_controller, action,
                                args.move_seconds, args.step_m, args.rotation_step_rad)
                            if abs(record["adapter"]["profile_duration_s"] - args.move_seconds) > 1e-6:
                                raise RuntimeError("Adapter changed requested action duration")
                            after = pose()
                            commanded_rotation = (before.rotation if tool_axis is None else
                                                  pin.rpy.rpyToMatrix(*action[3:6]) @ before.rotation)
                            quality = motion_quality(
                                before.translation, after.translation, action, ball,
                                float(np.linalg.norm(pin.log3(after.rotation @ commanded_rotation.T))),
                                float(np.linalg.norm(sim.v)))
                            record.update(quality=quality, q_after=sim.q.tolist(),
                                          v_after=sim.v.tolist(), tool_pose_after=after.homogeneous.tolist())
                            if tool_axis is not None:
                                record["pointing_error_after_rad"] = pointing_error(
                                    after.rotation, after.translation, ball, tool_axis)
                            if not quality["passed"]:
                                raise RuntimeError(f"Teacher motion check failed: {quality}")
                            record["status"] = "executed"
                            summary["samples"] += 1
                            print(f"  step {step + 1}: distance="
                                  f"{np.linalg.norm(ball - after.translation):.4f} m"
                                  + (f", pointing error={np.degrees(record['pointing_error_after_rad']):.2f} deg"
                                     if tool_axis is not None else ""), flush=True)
                        except BaseException as exc:
                            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                            raise
                        finally:
                            log.write(json.dumps(record, allow_nan=False) + "\n")
                            log.flush()
                final = pose()
                distance = float(np.linalg.norm(ball - final.translation))
                orientation_drift = float(np.linalg.norm(pin.log3(final.rotation @ home_pose.rotation.T)))
                final_pointing_error = (None if tool_axis is None else
                                        pointing_error(final.rotation, final.translation, ball, tool_axis))
                summary.update(final_distance_m=distance, final_orientation_drift_rad=orientation_drift,
                               final_pointing_error_rad=final_pointing_error,
                               final_q=sim.q.tolist(), final_v=sim.v.tolist())
                # Require the intended stand-off, not merely being closer to the centre.
                success = (summary["samples"] > 0 and abs(distance - args.stop_distance) <= 0.002
                           and (orientation_drift <= 0.02 if tool_axis is None else
                                final_pointing_error <= args.pointing_tolerance_rad))
                capture(sim, ep / "final.png", args.camera_position, args.camera_target, args.camera_mode)
                summary.update(success=bool(success), status="success" if success else "rejected")
                if not success:
                    summary["reason"] = "Endpoint outside stand-off/orientation tolerance, or max steps reached"
            except BaseException as exc:
                summary.update(status="error", success=False, error=f"{type(exc).__name__}: {exc}")
                # Stop on the first error instead of silently generating many bad episodes.
                raise
            finally:
                save_json(ep / "episode.json", summary)
                save_json(output / "dataset.json", manifest)
            print(" ", summary["status"].upper(), flush=True)
        manifest["complete"] = True
    finally:
        save_json(output / "dataset.json", manifest)
        for split in ("train", "validation"):
            candidates = [e["directory"] for e in manifest["episodes"]
                          if e["success"] and e["split"] == split]
            save_json(output / f"{split}_candidates.json", candidates)
        passed = sum(e["success"] for e in manifest["episodes"])
        print(f"\nNumerically successful episodes: {passed}/{len(manifest['episodes'])}")
        print("Review images before training. Candidate lists exclude failed episodes.")
        print("Saved:", output)


if __name__ == "__main__":
    main()
