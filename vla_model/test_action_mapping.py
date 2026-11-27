"""Simulator-only diagnostic. Copy beside vla_model/run_vla_sim.py.

Uses exactly the same drive_action adapter as the OpenVLA bridge, but supplies
known actions. Every test resets the simulation to the same initial state.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def toward_ball(position, ball, step_m, tolerance_m):
    offset = np.asarray(ball) - np.asarray(position)
    distance = float(np.linalg.norm(offset))
    if distance <= tolerance_m:
        return None
    # Never cross the ball centre, even if the initial distance is very small.
    return offset / distance * min(step_m, distance / 2.0)


def assess_move(before, after, requested_delta, ball, tolerance_m, rotation_error_rad,
                rotation_tolerance_rad):
    before, after, requested_delta, ball = [np.asarray(x, dtype=float) for x in
                                           (before, after, requested_delta, ball)]
    actual_delta = after - before
    step_length = float(np.linalg.norm(requested_delta))
    direction = requested_delta / step_length
    projected = float(actual_delta @ direction)
    cross_axis = float(np.linalg.norm(actual_delta - projected * direction))
    position_error = float(np.linalg.norm(actual_delta - requested_delta))
    distance_before = float(np.linalg.norm(ball - before))
    distance_after = float(np.linalg.norm(ball - after))
    return {
        "position_before_m": before.tolist(), "position_after_m": after.tolist(),
        "requested_delta_world_m": requested_delta.tolist(),
        "actual_delta_world_m": actual_delta.tolist(),
        "position_error_m": position_error,
        "motion_along_requested_direction_m": projected,
        "cross_axis_motion_m": cross_axis,
        "orientation_error_rad": float(rotation_error_rad),
        "distance_to_ball_before_m": distance_before,
        "distance_to_ball_after_m": distance_after,
        "distance_reduction_m": distance_before - distance_after,
        "mapping_pass": bool(projected > 0 and position_error <= tolerance_m
                             and rotation_error_rad <= rotation_tolerance_rad),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ball", nargs=3, type=float, required=True,
                        metavar=("X", "Y", "Z"),
                        help="Actual sphere centre in SIMULATOR WORLD coordinates, metres")
    parser.add_argument("--step-m", type=float, default=0.01)
    parser.add_argument("--move-seconds", type=float, default=5.0)
    parser.add_argument("--tolerance-mm", type=float, default=1.0)
    parser.add_argument("--rotation-tolerance-rad", type=float, default=0.02)
    parser.add_argument("--no-pause", action="store_true",
                        help="Run all tests without waiting for Enter")
    args = parser.parse_args()
    positive = [args.step_m, args.move_seconds, args.tolerance_mm,
                args.rotation_tolerance_rad]
    if not np.all(np.isfinite(args.ball)) or any(not np.isfinite(x) or x <= 0 for x in positive):
        parser.error("Ball coordinates must be finite; other numeric settings must be positive")
    tolerance_m = args.tolerance_mm / 1000.0
    if args.step_m <= tolerance_m:
        parser.error("--step-m must be larger than the position tolerance")
    dt = 0.001
    if abs(round(args.move_seconds / dt) * dt - args.move_seconds) > 1e-9:
        parser.error("--move-seconds must be a whole multiple of 0.001")

    import pinocchio as pin
    from sim.main_sim import kinnova_simulator, tracking_profile_controller
    from vla_model.run_vla_sim import drive_action

    sim = kinnova_simulator(
        init_config="HOME_POSITION", policy="computed_torque_joint",
        step_time=dt, sim_time=args.move_seconds, safety_on=False,
    )
    initial_q, initial_v = sim.q.copy(), sim.v.copy()
    ball = np.asarray(args.ball)

    def read_pose():
        pin.framesForwardKinematics(sim.model, sim.data, sim.q)
        return sim.data.oMf[sim.tip_frame].copy()

    def reset():
        # Reset numerical simulation state, rather than physically returning home.
        sim.q, sim.v = initial_q.copy(), initial_v.copy()
        sim.goal_acc = None
        sim.meshcat_viz.display(sim.q)

    initial_pose = read_pose()
    tests = [("+X", np.array([args.step_m, 0., 0.])),
             ("+Y", np.array([0., args.step_m, 0.])),
             ("+Z", np.array([0., 0., args.step_m]))]
    toward_delta = toward_ball(initial_pose.translation, ball, args.step_m, tolerance_m)
    if toward_delta is not None:
        tests.append(("toward_ball", toward_delta))
    else:
        print("Ball approach test skipped: tool already within position tolerance of centre.")

    output_dir = PROJECT_ROOT / "logs" / ("axis_test_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output_dir.mkdir(parents=True, exist_ok=False)
    report = {"settings": vars(args), "tool_frame": sim.model.frames[sim.tip_frame].name,
              "initial_q": initial_q.tolist(), "initial_v": initial_v.tolist(),
              "tests": [], "all_passed": False,
              "scope": "world-axis translation/IK/tracker diagnostic; not OpenVLA calibration"}
    report_path = output_dir / "results.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print("\nMeshcat:", sim.meshcat_viz.viewer.url())
    print("Measured tool frame:", report["tool_frame"])
    print("Ball centre [world metres]:", ball)
    print("Each test resets to HOME. Gripper orientation is held; no gripper actuation.")
    print("The +axis tests need not move toward the ball. Only the last test should.")
    print("Motion is in world axes, which need not match left/right/up on your screen.\n")
    save()

    try:
        for name, delta in tests:
            reset()
            if not args.no_pause:
                input(f"TEST {name}: press Enter to execute {delta * 1000} mm... ")
            before = read_pose()
            action = np.r_[delta, np.zeros(3), 0.0]
            result = {"name": name, "status": "started"}
            report["tests"].append(result)
            try:
                # This is the SAME Cartesian adapter used in your VLA rollout.
                result["adapter"] = drive_action(
                    sim, pin, tracking_profile_controller, action,
                    move_seconds=args.move_seconds,
                    translation_limit=args.step_m, rotation_limit=0.05,
                )
                after = read_pose()
                rotation_error = np.linalg.norm(pin.log3(after.rotation @ before.rotation.T))
                result.update(assess_move(
                    before.translation, after.translation, delta, ball,
                    tolerance_m, rotation_error, args.rotation_tolerance_rad,
                ))
                result["final_joint_speed_norm_rad_s"] = float(np.linalg.norm(sim.v))
                # Require at least half of the intended distance reduction, so a
                # tiny drift toward the ball is not declared a successful approach.
                approach_ok = name != "toward_ball" or (
                    result["distance_reduction_m"] >= 0.5 * np.linalg.norm(delta)
                )
                result["passed"] = bool(result["mapping_pass"] and approach_ok)
                result["status"] = "completed"
                sim.meshcat_viz.display(sim.q)
                print(f"  Requested [mm]: {np.round(delta * 1000, 3)}")
                print(f"  Actual    [mm]: {np.round(np.asarray(result['actual_delta_world_m']) * 1000, 3)}")
                print(f"  Position error: {1000 * result['position_error_m']:.3f} mm")
                print(f"  Orientation change: {result['orientation_error_rad']:.6f} rad")
                print(f"  Ball distance: {result['distance_to_ball_before_m']:.6f} -> "
                      f"{result['distance_to_ball_after_m']:.6f} m")
                print("  RESULT:", "PASS" if result["passed"] else "FAIL")
                if not args.no_pause:
                    input("Inspect this endpoint in Meshcat; Enter continues... ")
            except Exception as exc:
                result.update(status="error", passed=False,
                              error=f"{type(exc).__name__}: {exc}")
                print(f"  ERROR: {exc}")
                print("  Stopping diagnostic; inspect results.json. Increase --move-seconds if required.")
                break
            finally:
                save()
    except KeyboardInterrupt:
        report["interrupted"] = True
        print("\nDiagnostic interrupted.")
    finally:
        report["all_passed"] = (len(report["tests"]) == 4 and
                                 not report.get("interrupted", False) and
                                 all(r.get("passed", False) for r in report["tests"]))
        save()
        print("\nResults:", report_path)
        if report["all_passed"]:
            print("All four checks passed at HOME: world translation + IK + tracking are consistent.")
            print("This does NOT establish OpenVLA's action frame or camera alignment.")
        else:
            print("Not all four checks passed. Diagnose these results before interpreting VLA behavior.")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
