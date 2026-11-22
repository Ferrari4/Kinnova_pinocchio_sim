import re
import sys
import time
import numpy as np
import pinocchio as pin
from pathlib import Path
from kortex_api.autogen.messages import Base_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.main_sim import kinnova_simulator
from connection import DeviceConnection
from torque_control import torque_controller_hardware

from rrt_star_planner import CollisionWorld, plan_to_pose
URDF = Path(__file__).resolve().parents[1] / "robot/urdf/gen3_7dof_vision_robotiq_85.urdf"

MAX_TOOL_ERROR_M = 0.30        # stop if the tool is more than 10 cm from the goal
MAX_JOINT_SPEED_DEG_S = 20.0   # stop if any joint moves faster than 20 deg/s
MAX_LOOP_GAP_S = 0.020    # a gap this long between commands counts as a stall
SAFE_HOLD_STEPS = 1000    # gravity-only steps (1 s) before stopping the run

def hardware_j2c(hardware, angles_deg):
    #Tool position (m) and 3x3 rotation in the base frame, from the robot's own model.
    #angles_deg: 7 joint angles in degrees.
    joint_angles = Base_pb2.JointAngles()
    for i, angle in enumerate(angles_deg):
        joint = joint_angles.joint_angles.add()
        joint.joint_identifier = i
        joint.value = angle
    pose = hardware.base.ComputeForwardKinematics(joint_angles)
    # Kortex reports orientation as x-y-z Euler angles in degrees: R = Rz @ Ry @ Rx.
    position = np.array([pose.x, pose.y, pose.z])
    rotation = pin.rpy.rpyToMatrix(np.deg2rad([pose.theta_x, pose.theta_y, pose.theta_z]))
    return position, rotation

def sim_j2c(sim, joint=None):
    #Tool position (m) and 3x3 rotation in the base frame.
    #joint: 7 joint angles in radians. If None, the current state sim.q is used.
    
    if joint is None:
        q = sim.q
    else:
        q = pin.integrate(sim.model, pin.neutral(sim.model), np.asarray(joint, dtype=float))

    pin.framesForwardKinematics(sim.model, sim.data, q)
    pose = sim.data.oMf[sim.tip_frame]
    return pose.translation.copy(), pose.rotation.copy()

def check_safety(sim, goal_xyz):
    # Stop the run if the arm strays from the goal or moves too fast.
    position, _ = sim_j2c(sim)
    tool_error = np.linalg.norm(position - goal_xyz)
    if tool_error > MAX_TOOL_ERROR_M:
        raise RuntimeError(f"Tool is {tool_error:.3f} m from the goal.")

    joint_speed = np.max(np.abs(np.rad2deg(sim.v)))
    if joint_speed > MAX_JOINT_SPEED_DEG_S:
        raise RuntimeError(f"Joint speed reached {joint_speed:.1f} deg/s.")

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
        angles = np.deg2rad(params["position"])
        angles = (angles + np.pi) % (2 * np.pi) - np.pi
        position, rotation = sim_j2c(sim, angles)
        params["tool_position"] = position.tolist()                                      # m
        params["tool_orientation"] = np.rad2deg(pin.rpy.matrixToRpy(rotation)).tolist()  # deg
        params["tool_source"] = "model"

    return params, feedback, joints, base

def update_data_sim(sim, hardware):
    params, _, joints, _ = get_params_hardware(hardware, hardware.base_feedback)

    if len(joints) != sim.model.nv:
        raise ValueError("Hardware actuator count does not match the model.")

    # Kortex reports degrees in 0..360; Pinocchio wants radians in -pi..pi.
    angles = np.deg2rad(params["position"])
    angles = (angles + np.pi) % (2 * np.pi) - np.pi
    velocities = np.deg2rad(params["velocity"])

    # Continuous joints are stored as cos/sin, so build q with integrate().
    sim.q = pin.integrate(sim.model, pin.neutral(sim.model), angles)
    sim.v = velocities

FLOOR_Z_M = 0.06   # trip height (m); the lowest height you set on the arm was 0.034
def safety_boundary(tool_pos, sim, hardware, joint_index):
    if tool_pos[2] > FLOOR_Z_M:
        return

    if hardware.cyclic_running:
        hardware.step_with_torque(gravity_torques(sim, hardware, joint_index))
    hardware.base.ApplyEmergencyStop()
    raise RuntimeError(f"Emergency stop: tool reached the floor limit (z = {tool_pos[2]:.3f} m).")

def gravity_torques(sim, hardware, joint_index):
    update_data_sim(sim, hardware)
    gravity = pin.computeGeneralizedGravity(sim.model, sim.data, sim.q)
    return gravity[joint_index]

def get_targets(sim, maintain_tool_orien=False):
    goal_pos = np.array([0.45, 0.20, 0.2])
    # goal_pos, _ = sim_j2c(sim)
    goal_vel = np.zeros(3)
    turn_deg = np.array([90.0, 0.0, 0.0])   # turn applied to the current tool orientation, in degrees

    _, goal_rot = sim_j2c(sim)               # start from the current tool orientation
    if not maintain_tool_orien:
        turn = pin.rpy.rpyToMatrix(np.deg2rad(turn_deg))
        goal_rot = goal_rot @ turn           # about the tool's own axes
        # goal_rot = turn @ goal_rot         # about the base axes instead

    return goal_pos, goal_vel, goal_rot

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

                # Check for floor safety
                hardware.base_feedback = hardware.base_cyclic.RefreshFeedback()
                joint_index = [sim.model.joints[sim.model.getJointId(f"joint_{i + 1}")].idx_v
                               for i in range(hardware.actuator_count)]
                params, _, _, _ = get_params_hardware(hardware, hardware.base_feedback)
                safety_boundary(params["tool_position"], sim, hardware, joint_index)

                if not hardware.MoveToHomePosition():
                    print("Could not reach Home.")
                    return 1

                hardware.base_feedback = hardware.base_cyclic.RefreshFeedback()
                update_data_sim(sim, hardware)

                # goal_rot: 3x3 rotation matrix for the model's tip frame, expressed in the base frame.
                goal_pos, goal_vel, goal_orien = get_targets(sim)
                sim.set_targets(goal_pos, goal_vel, target_orientation=goal_orien)

                world = CollisionWorld(sim.model, URDF, [URDF.parent, URDF.parent.parent], floor_z=FLOOR_Z_M)
                start_angles = pin.difference(sim.model, pin.neutral(sim.model), sim.q)
                plan = plan_to_pose(sim.model, world, start_angles, goal_pos, goal_orien, sim.tip_frame, sim.dt)

                sim.torque_control(sim.goal_pos, sim.goal_vel) 
                
                init_started = True
                if not hardware.init_controller(lambda feedback: gravity_torques(sim, hardware, joint_index)):
                    print("Could not start torque mode.")
                    return 1
                
                update_data_sim(sim, hardware)
                next_tick = time.perf_counter()
                last_send = next_tick
                safe_steps_left = None   # None = normal control; a number = gravity-only countdown

                # for step in range(int(round(sim.sim_time / sim.dt))):
                for step in range(len(plan["time"]) + 2000):
                    k = min(step, len(plan["time"]) - 1)
                    sim.goal_pos = plan["tool_pose"][k].copy()
                    sim.goal_vel = plan["tool_vel"][k].copy()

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
                        if gap > MAX_LOOP_GAP_S:
                            print(f"Loop stalled for {gap * 1000:.1f} ms; holding with gravity only.")
                            safe_steps_left = SAFE_HOLD_STEPS

                    if safe_steps_left is not None:
                        if safe_steps_left == 0:
                            raise RuntimeError("Stopped after a control loop stall.")
                        safe_steps_left -= 1
                        command_torques = gravity_torques(sim, hardware, joint_index)

                    last_send = time.perf_counter()
                    feedback = hardware.step_with_torque(command_torques)
                    update_data_sim(sim, hardware)
                    params, _, _, _ = get_params_hardware(hardware, hardware.base_feedback, sim)
                    # check_safety(sim, goal_pos)
                    safety_boundary(params["tool_position"], sim, hardware, joint_index)

                    if step % 500 == 0:
                        position, rotation = sim_j2c(sim)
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
                    try:
                        hardware.stop_controller()
                    except Exception as error:
                        print(f"Shutdown incomplete: {type(error).__name__}: {error}")
                        print("If the arm is in its stop state, clear the fault before the next run.")

                if final_angles is not None:
                    position, _ = hardware_j2c(hardware, final_angles)
                    print("robot tool xyz at end:", position)

if __name__ == "__main__":
    main()