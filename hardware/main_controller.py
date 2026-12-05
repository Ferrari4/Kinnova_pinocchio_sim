import sys
import json
import time
import numpy as np
import pinocchio as pin
from pathlib import Path
from kortex_api.autogen.messages import Base_pb2
from connection import DeviceConnection
from torque_control import torque_controller_hardware
from hardware_recorder import HardwareRunRecorder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.main_sim import kinnova_simulator, targets_from_config

# MAX_TOOL_ERROR_M = 0.30        # stop if the tool is more than 10 cm from the goal
# MAX_JOINT_SPEED_DEG_S = 20.0   # stop if any joint moves faster than 20 deg/s
# MAX_LOOP_GAP_S = 0.020    # a gap this long between commands counts as a stall
# SAFE_HOLD_STEPS = 1000    # gravity-only steps (1 s) before stopping the run
# FLOOR_Z_M = 0.06   # trip height (m); the lowest height you set on the arm was 0.034

# Tool position (m) and 3x3 rotation in the base frame, from the robot's own model.
# Kortex reports orientation as x-y-z Euler angles in degrees: R = Rz @ Ry @ Rx.
# angles_deg: 7 joint angles in degrees.

CONFIG_PATH = Path(__file__).with_name("hardware_run.json")
SIM_CONFIG_PATH = PROJECT_ROOT / "sim" / "sim_run.json"

def hardware_j2c(hardware, angles_deg):
    joint_angles = Base_pb2.JointAngles()
    for i, angle in enumerate(angles_deg):
        joint = joint_angles.joint_angles.add()
        joint.joint_identifier = i
        joint.value = angle
    pose = hardware.base.ComputeForwardKinematics(joint_angles)
    position = np.array([pose.x, pose.y, pose.z])
    rotation = pin.rpy.rpyToMatrix(np.deg2rad([pose.theta_x, pose.theta_y, pose.theta_z]))
    return position, rotation

# Tool position (m) and 3x3 rotation in the base frame.
# Joint: 7 joint angles in radians. If None, the current state sim.q is used.

def sim_j2c(sim, joint=None):
    if joint is None:
        q = sim.q
    else:
        q = pin.integrate(sim.model, pin.neutral(sim.model), np.asarray(joint, dtype=float))
    pin.framesForwardKinematics(sim.model, sim.data, q)
    pose = sim.data.oMf[sim.tip_frame]
    return pose.translation.copy(), pose.rotation.copy()

# Stop the run if the arm strays from the goal or moves too fast.
def check_safety(sim, goal_xyz, safety):
    position, _ = sim_j2c(sim)
    tool_error = np.linalg.norm(position - goal_xyz)
    if tool_error > safety["max_tool_error_m"]:
        raise RuntimeError(f"Tool is {tool_error:.3f} m from the goal.")

    joint_speed = np.max(np.abs(np.rad2deg(sim.v)))
    if joint_speed > safety["max_joint_speed_deg_s"]:
        raise RuntimeError(f"Joint speed reached {joint_speed:.1f} deg/s.")

# Floor safety
def safety_boundary(tool_pos, sim, hardware, joint_index, floor_z_m):
    if tool_pos[2] > floor_z_m:
        return

    if hardware.cyclic_running:
        hardware.step_with_torque(gravity_torques(sim, hardware, joint_index))
    hardware.base.ApplyEmergencyStop()
    raise RuntimeError(f"Emergency stop: tool reached the floor limit (z = {tool_pos[2]:.3f} m).")

def feedback_to_model(sim, position_deg, velocity_deg):
    if len(position_deg) != sim.model.nv or len(velocity_deg) != sim.model.nv:
        raise ValueError("Hardware actuator count does not match the model.")

    angles = np.zeros(sim.model.nv)
    velocities = np.zeros(sim.model.nv)
    for i in range(sim.model.nv):
        name = f"joint_{i + 1}"
        if not sim.model.existJointName(name):
            raise ValueError(f"Model is missing {name}.")
        joint = sim.model.joints[sim.model.getJointId(name)]
        if joint.nv != 1:
            raise ValueError(f"Expected one velocity coordinate for {name}.")
        angle = np.deg2rad(position_deg[i])
        angles[joint.idx_v] = (angle + np.pi) % (2 * np.pi) - np.pi
        velocities[joint.idx_v] = np.deg2rad(velocity_deg[i])

    if not np.all(np.isfinite(angles)) or not np.all(np.isfinite(velocities)):
        raise ValueError("Hardware feedback contains non-finite values.")
    return angles, velocities

def get_params_hardware(hardware, feedback=None, sim=None):
    """Read the current state reported by the robot (raw Kortex units).

    sim: pass the model to get a live tool pose while the arm is in torque mode,
         where the robot's own tool pose is frozen.
    """
    if feedback is None:
        feedback = hardware.base_cyclic.RefreshFeedback()
    joints = feedback.actuators
    base = feedback.base

    params = {
        "position": [j.position for j in joints],              # deg
        "velocity": [j.velocity for j in joints],              # deg/s
        "torque": [j.torque for j in joints],                  # Nm
        "current": [j.current_motor for j in joints],          # A
        "voltage": [j.voltage for j in joints],                # V
        "temperature": [j.temperature_motor for j in joints],  # deg C
        "tool_position": [base.tool_pose_x, base.tool_pose_y, base.tool_pose_z],                    # m
        "tool_orientation": [base.tool_pose_theta_x, base.tool_pose_theta_y, base.tool_pose_theta_z],  # deg
        "tool_source": "robot",
    }

    # In torque mode the robot stops updating its tool pose, so compute it from the model.
    if sim is not None and hardware.cyclic_running:
        angles, _ = feedback_to_model(sim, params["position"], params["velocity"])
        position, rotation = sim_j2c(sim, angles)
        params["tool_position"] = position.tolist()                                      # m
        params["tool_orientation"] = np.rad2deg(pin.rpy.matrixToRpy(rotation)).tolist()  # deg
        params["tool_source"] = "model"

    return params, feedback, joints, base

def update_data_to_sim(sim, hardware):
    params, _, _, _ = get_params_hardware(hardware, hardware.base_feedback)
    angles, velocities = feedback_to_model(sim, params["position"], params["velocity"])

    # Continuous joints are stored as cos/sin, so build q with integrate().
    sim.q = pin.integrate(sim.model, pin.neutral(sim.model), angles)
    sim.v = velocities

def gravity_torques(sim, hardware, joint_index):
    update_data_to_sim(sim, hardware)
    gravity = pin.computeGeneralizedGravity(sim.model, sim.data, sim.q)
    return gravity[joint_index]

def control_run(run, config, sim_config):
    policy = sim_config["policy"]
    connection = config["connection"]
    ip, username, password = connection["ip"], connection["username"], connection["password"]
    safety = config["safety"]
    print_every = int(config["print_every_steps"])

    with DeviceConnection.createTcpConnection(ip, username, password) as router:
        with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
            hardware = torque_controller_hardware(router, router_real_time)
            init_started = False
            final_angles = None
            recorder = None
            exit_code = 1
            try:
                sim = kinnova_simulator(init_config=config["init_config"],
                        policy=policy,
                        step_time=config["step_time"],
                        sim_time=config["run_time"],
                        safety_on=config["safety_on"])

                if hardware.actuator_count != sim.model.nv:
                    raise ValueError("Hardware actuator count does not match the model.")

                # Check for floor safety
                hardware.base_feedback = hardware.base_cyclic.RefreshFeedback()
                joint_index = [sim.model.joints[sim.model.getJointId(f"joint_{i + 1}")].idx_v
                               for i in range(hardware.actuator_count)]
                params, _, _, _ = get_params_hardware(hardware, hardware.base_feedback)
                safety_boundary(params["tool_position"], sim, hardware, joint_index, safety["floor_z_m"])

                if not hardware.MoveToHomePosition():
                    print("Could not reach Home.")
                    return 1

                hardware.base_feedback = hardware.base_cyclic.RefreshFeedback()
                update_data_to_sim(sim, hardware)

                # Targets are read the same way as in the simulator (sim/main_sim.py).
                targets = targets_from_config(sim, sim_config)
                if "goal_pos" not in targets:
                    raise NotImplementedError(f"{policy} is not wired into the hardware loop yet.")
                # One call for every policy: the simulator decides what the values mean.
                sim.set_targets(targets["goal_pos"], targets["goal_vel"],
                                target_orientation=targets.get("goal_orien"),
                                target_angular_velocity=targets.get("goal_rotvel"))
                goal_pos = sim.goal_tool_pose[:3, 3].copy()      # tool goal, base frame (m)
                goal_orien = sim.goal_tool_pose[:3, :3].copy()   # 3x3 rotation, base frame
                # The target is shared with the simulator, where a low goal is harmless.
                if goal_pos[2] <= safety["floor_z_m"]:
                    raise ValueError(f"Target height {goal_pos[2]:.3f} m is at or below the floor "
                                     f"limit {safety['floor_z_m']:.3f} m; torque mode was not started.")

                sim.torque_control(sim.goal_pos, sim.goal_vel)

                init_started = True
                if not hardware.init_controller(lambda feedback: gravity_torques(sim, hardware, joint_index)):
                    print("Could not start torque mode.")
                    return 1

                update_data_to_sim(sim, hardware)
                recorder = HardwareRunRecorder(sim)
                run["recorder"] = recorder
                recorder.record(sim, hardware.base_feedback, 0.0)
                run_started = time.perf_counter()
                next_tick = run_started
                last_send = next_tick
                safe_steps_left = None   # None = normal control; a number = gravity-only countdown

                for step in range(int(round(sim.sim_time / sim.dt))):
                    if safe_steps_left is None:
                        tau_nominal = sim.torque_control(sim.goal_pos, sim.goal_vel)
                        tau = np.clip(tau_nominal, -sim.model.effortLimit, sim.model.effortLimit)

                        if tau.shape != (sim.model.nv,) or not np.all(np.isfinite(tau)):
                            raise ValueError("Controller produced invalid torque commands.")

                        if np.any(np.abs(tau) > sim.model.effortLimit + 1e-9):
                            raise ValueError("Commanded torque exceeds model torque limits.")

                        command_torques = tau[joint_index]

                        # Stall guard: if too long has passed since the last command, the
                        # controller's torque is stale. Fall back to gravity only.
                        gap = time.perf_counter() - last_send
                        if gap > safety["max_loop_gap_s"]:
                            print(f"Loop stalled for {gap * 1000:.1f} ms; holding with gravity only.")
                            safe_steps_left = int(safety["safe_hold_steps"])

                    if safe_steps_left is not None:
                        if safe_steps_left == 0:
                            raise RuntimeError("Stopped after a control loop stall.")
                        safe_steps_left -= 1
                        command_torques = gravity_torques(sim, hardware, joint_index)
                        # Same command in model order, for the recorder.
                        tau = np.zeros(sim.model.nv)
                        tau[joint_index] = command_torques
                        tau_nominal = tau

                    last_send = time.perf_counter()
                    command_time = last_send - run_started
                    # Note the attempt first, so a timed-out exchange still leaves a trace.
                    recorder.metadata.update(
                        last_attempted_command_time_s=command_time,
                        last_attempted_command_model_order_Nm=tau.copy(),
                        last_exchange_response_received=False,
                    )
                    feedback = hardware.step_with_torque(command_torques)
                    received_time = time.perf_counter() - run_started
                    recorder.metadata["last_exchange_response_received"] = True
                    update_data_to_sim(sim, hardware)
                    recorder.record(sim, feedback, received_time,
                                    tau=tau, requested=tau_nominal, command_time=command_time)
                    params, _, _, _ = get_params_hardware(hardware, hardware.base_feedback, sim)
                    
                    if safety["check_tracking"]:
                        check_safety(sim, goal_pos, safety)
                    safety_boundary(params["tool_position"], sim, hardware, joint_index, safety["floor_z_m"])

                    if step % print_every == 0:
                        position, rotation = sim_j2c(sim)
                        angle = np.rad2deg(np.linalg.norm(pin.log3(goal_orien @ rotation.T)))
                        print(f"step {step}: tool error {np.linalg.norm(position - goal_pos):.4f} m, "
                              f"orientation error {angle:.1f} deg")

                    next_tick += sim.dt
                    delay = next_tick - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_tick = time.perf_counter()
                final_angles = [a.position for a in hardware.base_feedback.actuators]
                recorder.finish("completed")
                exit_code = 0

            except KeyboardInterrupt as error:
                print("\nStopped by user (Ctrl+C).")
                if recorder is not None:
                    recorder.finish("interrupted", error)
            except Exception as error:
                print(f"Run stopped: {type(error).__name__}: {error}")
                if recorder is not None:
                    recorder.finish("failed", error)
            finally:
                # Always hand the arm back to position mode.
                if init_started:
                    try:
                        hardware.stop_controller()
                    except Exception as error:
                        exit_code = 1
                        if recorder is not None:
                            recorder.finish("cleanup_failed", error)
                        print(f"Shutdown incomplete: {type(error).__name__}: {error}")
                        print("If the arm is in its stop state, clear the fault before the next run.")

                if final_angles is not None:
                    position, _ = hardware_j2c(hardware, final_angles)
                    print("robot tool xyz at end:", position)

            return exit_code

def main(config, sim_config):
    run = {"recorder": None}
    try:
        return control_run(run, config, sim_config)
    finally:
        # The arm is back in position mode and the connections are closed
        # before any CSV or plotting work starts.
        if run["recorder"] is not None:
            try:
                run["recorder"].save()
            except Exception as error:
                print(f"Hardware recording save failed: {type(error).__name__}: {error}")

if __name__ == "__main__":
    with CONFIG_PATH.open(encoding="utf-8") as file:
        hardware_config = json.load(file)
    with SIM_CONFIG_PATH.open(encoding="utf-8") as file:
        sim_config = json.load(file)
    raise SystemExit(main(hardware_config, sim_config))