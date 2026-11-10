import sys
import time
import numpy as np
import pinocchio as pin
from pathlib import Path
from kortex_api.autogen.messages import ActuatorConfig_pb2, Base_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main_sim import kinnova_simulator
from connection import DeviceConnection
from torque_control import torque_controller_hardware

MAX_TOOL_ERROR_M = 0.10        # stop if the tool is more than 10 cm from the goal
MAX_JOINT_SPEED_DEG_S = 20.0   # stop if any joint moves faster than 20 deg/s

def robot_tool_xyz(hardware, angles_deg):
    """Ask the robot for its own tool position at the given joint angles (deg)."""
    joint_angles = Base_pb2.JointAngles()
    for i, angle in enumerate(angles_deg):
        joint = joint_angles.joint_angles.add()
        joint.joint_identifier = i
        joint.value = angle
    pose = hardware.base.ComputeForwardKinematics(joint_angles)
    return [pose.x, pose.y, pose.z]

def start_torque_mode(sim, hardware, joint_index):
    """Switch to torque mode joint by joint, sending model gravity throughout."""

    def send_gravity():
        update_data_sim(sim, hardware)
        gravity = pin.computeGeneralizedGravity(sim.model, sim.data, sim.q)
        hardware.step_with_torque(gravity[joint_index])

    # Start the command from the measured joint positions.
    for i in range(hardware.actuator_count):
        hardware.base_command.actuators[i].flags = 1
        hardware.base_command.actuators[i].position = hardware.base_feedback.actuators[i].position

    servo = Base_pb2.ServoingModeInformation()
    servo.servoing_mode = Base_pb2.LOW_LEVEL_SERVOING
    hardware.base.SetServoingMode(servo)
    send_gravity()

    mode = ActuatorConfig_pb2.ControlModeInformation()
    mode.control_mode = ActuatorConfig_pb2.ControlMode.Value("TORQUE")
    for device_id in range(1, hardware.actuator_count + 1):
        hardware.actuator_config.SetControlMode(mode, device_id)
        send_gravity()

    hardware.cyclic_running = True

def check_safety(sim, goal_xyz):
    """Stop the run if the arm strays from the goal or moves too fast."""
    position, _ = joint_2_cart(sim)
    tool_error = np.linalg.norm(position - goal_xyz)
    if tool_error > MAX_TOOL_ERROR_M:
        raise RuntimeError(f"Tool is {tool_error:.3f} m from the goal.")

    joint_speed = np.max(np.abs(np.rad2deg(sim.v)))
    if joint_speed > MAX_JOINT_SPEED_DEG_S:
        raise RuntimeError(f"Joint speed reached {joint_speed:.1f} deg/s.")

def get_params(hardware, feedback=None):
    """Read the current state reported by the robot (raw Kortex units)."""
    if feedback is None:
        feedback = hardware.base_cyclic.RefreshFeedback()
    joints = feedback.actuators
    base = feedback.base

    return {
        "position": [j.position for j in joints],              # deg
        "velocity": [j.velocity for j in joints],              # deg/s
        "torque": [j.torque for j in joints],                  # Nm
        "current": [j.current_motor for j in joints],          # A
        "voltage": [j.voltage for j in joints],                # V
        "temperature": [j.temperature_motor for j in joints],  # deg C
        "tool_position": [base.tool_pose_x, base.tool_pose_y, base.tool_pose_z],                    # m
        "tool_orientation": [base.tool_pose_theta_x, base.tool_pose_theta_y, base.tool_pose_theta_z],  # deg
    }, feedback, joints, base

def update_data_sim(sim, hardware):
    params, _, joints, _ = get_params(hardware, hardware.base_feedback)

    if len(joints) != sim.model.nv:
        raise ValueError("Hardware actuator count does not match the model.")

    # Kortex reports degrees in 0..360; Pinocchio wants radians in -pi..pi.
    angles = np.deg2rad(params["position"])
    angles = (angles + np.pi) % (2 * np.pi) - np.pi
    velocities = np.deg2rad(params["velocity"])

    # Continuous joints are stored as cos/sin, so build q with integrate().
    sim.q = pin.integrate(sim.model, pin.neutral(sim.model), angles)
    sim.v = velocities

def joint_2_cart(sim, joint=None):
    """Tool position (m) and 3x3 rotation in the base frame.

    joint: 7 joint angles in radians. If None, the current state sim.q is used.
    """
    if joint is None:
        q = sim.q
    else:
        q = pin.integrate(sim.model, pin.neutral(sim.model), np.asarray(joint, dtype=float))

    pin.framesForwardKinematics(sim.model, sim.data, q)
    pose = sim.data.oMf[sim.tip_frame]
    return pose.translation.copy(), pose.rotation.copy()

def main():
    ip = "192.168.1.10"
    username = "admin"
    password = "admin"

    with DeviceConnection.createTcpConnection(ip, username, password) as router:
        with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
            hardware = torque_controller_hardware(router, router_real_time)
            init_started = False   
            final_angles = None
            try:
                sim = kinnova_simulator(init_config="HOME_POSITION",
                        policy="PID_task",
                        step_time=0.001,
                        sim_time=10.0,
                        safety_on=False)

                if hardware.actuator_count != sim.model.nv:
                    raise ValueError("Hardware actuator count does not match the model.")

                if not hardware.MoveToHomePosition():
                    print("Could not reach Home.")
                    return 1

                hardware.base_feedback = hardware.base_cyclic.RefreshFeedback()
                update_data_sim(sim, hardware)
                base = hardware.base_feedback.base
                print("robot tool xyz at start:", [base.tool_pose_x, base.tool_pose_y, base.tool_pose_z])
                # goal_pos, _ = joint_2_cart(sim)
                # goal_pos=np.array([0.45, 0.25, 0.45])
                goal_pos = np.array([0.45, 0.20, 0.45])
                goal_vel = np.zeros(3)
                sim.set_targets(goal_pos, goal_vel)
                joint_index = [sim.model.joints[sim.model.getJointId(f"joint_{i + 1}")].idx_v
                for i in range(hardware.actuator_count)]
                sim.torque_control(sim.goal_pos, sim.goal_vel) 

                # Prepare the model/viewer before enabling hardware torque mode.
                init_started = True  
                start_torque_mode(sim, hardware, joint_index)

                update_data_sim(sim, hardware)
                next_tick = time.perf_counter()

                for step in range(int(round(sim.sim_time / sim.dt))):
                    tau_nominal = sim.torque_control(sim.goal_pos, sim.goal_vel)
                    tau = np.clip(tau_nominal, -sim.model.effortLimit, sim.model.effortLimit)
                    
                    if tau.shape != (sim.model.nv,) or not np.all(np.isfinite(tau)):
                        raise ValueError("Controller produced invalid torque commands.")
                    
                    if np.any(np.abs(tau) > sim.model.effortLimit + 1e-9):
                        raise ValueError("Commanded torque exceeds model torque limits.")

                    command_torques = tau[joint_index]
                    feedback = hardware.step_with_torque(command_torques)

                    update_data_sim(sim, hardware)
                    # check_safety(sim,goal_pos)

                    if step % 500 == 0:
                        position, rotation = joint_2_cart(sim)
                        angle = np.rad2deg(np.linalg.norm(pin.log3(sim.goal_pos[:3, :3] @ rotation.T)))
                        print(f"step {step}: tool error {np.linalg.norm(position - goal_pos):.4f} m, "
                              f"orientation error {angle:.1f} deg")

                    next_tick += sim.dt
                    delay = next_tick - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_tick = time.perf_counter()  
                base = hardware.base_feedback.base
                final_angles = [a.position for a in hardware.base_feedback.actuators]
            
            except KeyboardInterrupt:
                print("\nStopped by user (Ctrl+C).")
            except Exception as error:
                print(f"Run stopped: {type(error).__name__}: {error}")
            finally:
                # Always hand the arm back to position mode.
                if init_started:
                    hardware.stop_controller()

                if final_angles is not None:
                    print("robot tool xyz at end:", robot_tool_xyz(hardware, final_angles))

if __name__ == "__main__":
    main()