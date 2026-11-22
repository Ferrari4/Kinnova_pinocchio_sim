"""Print the robot-reported tool pose next to the one the Pinocchio model calculates
from the arm's measured joint angles.

Read-only: it only requests feedback from the robot. It sends no motion command, no Home
action, and changes no servoing or control mode.

Save this next to test_pose.py (hardware/test codes/) and run it from the project root.
Stop it with Ctrl+C.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin

HARDWARE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = HARDWARE_DIR.parent
sys.path.insert(0, str(HARDWARE_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from connection import DeviceConnection
from sim.main_sim import kinnova_simulator
from kortex_api.RouterClient import RouterClientSendOptions
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient

INTERVAL_S = 0.5   # time between printed readings


def model_configuration(model, feedback):
    """Pinocchio configuration q built from the measured joint angles in the feedback."""
    angles = np.zeros(model.nv)
    for i, actuator in enumerate(feedback.actuators):
        joint = model.joints[model.getJointId(f"joint_{i + 1}")]
        # Kortex reports degrees in 0..360; Pinocchio wants radians in -pi..pi.
        angles[joint.idx_v] = (np.deg2rad(actuator.position) + np.pi) % (2 * np.pi) - np.pi
    return pin.integrate(model, pin.neutral(model), angles)


def main():
    ip = "192.168.1.10"
    username = "admin"
    password = "admin"

    # Same model and tip frame the controller uses. This only builds the model.
    sim = kinnova_simulator(init_config="HOME_POSITION",
                            policy="PID_task",
                            step_time=0.001,
                            sim_time=10.0,
                            safety_on=False)
    model = sim.model
    data = model.createData()
    # Compare at the tool point (gripper_tool_frame) when the simulator defines it.
    frame_id = getattr(sim, "tip_frame_finger", sim.tip_frame)
    tip_name = model.frames[frame_id].name

    options = RouterClientSendOptions()
    options.timeout_ms = 2000

    with DeviceConnection.createTcpConnection(ip, username, password) as router:
        actuator_count = BaseClient(router).GetActuatorCount(options=options).count
        if actuator_count != model.nv:
            raise ValueError("Hardware actuator count does not match the model.")

        with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
            cyclic = BaseCyclicClient(router_real_time)

            print(f"\nModel frame compared: {tip_name}")
            print("robot = tool pose reported by the robot, model = tool pose from the Pinocchio model.")
            print("Position in m, orientation as x-y-z angles in deg. Press Ctrl+C to stop.\n")

            while True:
                # Read feedback only: never call Refresh() or RefreshCommand().
                feedback = cyclic.RefreshFeedback(options=options)
                base = feedback.base

                # Robot-reported tool pose. Live here, because the arm stays in high-level mode.
                robot_pos = np.array([base.tool_pose_x, base.tool_pose_y, base.tool_pose_z])
                robot_ori = np.array([base.tool_pose_theta_x, base.tool_pose_theta_y,
                                      base.tool_pose_theta_z])
                robot_rot = pin.rpy.rpyToMatrix(np.deg2rad(robot_ori))

                # Model tool pose from the measured joint angles.
                q = model_configuration(model, feedback)
                pin.framesForwardKinematics(model, data, q)
                pose = data.oMf[frame_id]
                model_pos = pose.translation
                model_ori = np.rad2deg(pin.rpy.matrixToRpy(pose.rotation))

                gap = robot_pos - model_pos
                angle = np.rad2deg(np.linalg.norm(pin.log3(robot_rot @ pose.rotation.T)))

                print(f"robot xyz [{robot_pos[0]:8.4f} {robot_pos[1]:8.4f} {robot_pos[2]:8.4f}]   "
                      f"orientation [{robot_ori[0]:8.2f} {robot_ori[1]:8.2f} {robot_ori[2]:8.2f}]")
                print(f"model xyz [{model_pos[0]:8.4f} {model_pos[1]:8.4f} {model_pos[2]:8.4f}]   "
                      f"orientation [{model_ori[0]:8.2f} {model_ori[1]:8.2f} {model_ori[2]:8.2f}]")
                print(f"gap   xyz [{gap[0]:8.4f} {gap[1]:8.4f} {gap[2]:8.4f}]   "
                      f"distance {np.linalg.norm(gap):.4f} m, rotation {angle:.2f} deg\n")
                time.sleep(INTERVAL_S)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as error:
        print(f"\nFailed: {type(error).__name__}: {error}")
        raise SystemExit(1)