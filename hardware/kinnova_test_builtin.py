"""Move to a point with Kinova's built-in controller and report the final error."""

import sys
import time
import threading
from pathlib import Path

import numpy as np
from kortex_api.autogen.messages import Base_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main_sim import kinnova_simulator
from connection import DeviceConnection
from torque_control import torque_controller_hardware
from test_torque import update_data_sim, joint_2_cart

TARGET_POS = np.array([0.45, -0.20, 0.45])   # same point as the torque test (m)


def read_tool_xyz(sim, hardware):
    """Tool position from the model, using a fresh joint reading."""
    hardware.base_feedback = hardware.base_cyclic.RefreshFeedback()
    update_data_sim(sim, hardware)
    position, _ = joint_2_cart(sim)
    return position


def move_builtin(hardware, displacement):
    """Shift the tool by `displacement` (m), keeping its orientation."""
    base = hardware.base_cyclic.RefreshFeedback().base

    action = Base_pb2.Action()
    action.name = "Built-in Cartesian move"
    pose = action.reach_pose.target_pose
    pose.x = base.tool_pose_x + displacement[0]
    pose.y = base.tool_pose_y + displacement[1]
    pose.z = base.tool_pose_z + displacement[2]
    pose.theta_x = base.tool_pose_theta_x
    pose.theta_y = base.tool_pose_theta_y
    pose.theta_z = base.tool_pose_theta_z

    done = threading.Event()
    handle = hardware.base.OnNotificationActionTopic(
        hardware.check_for_end_or_abort(done), Base_pb2.NotificationOptions())
    hardware.base.ExecuteAction(action)
    finished = done.wait(hardware.ACTION_TIMEOUT_DURATION)
    hardware.base.Unsubscribe(handle)
    return finished


def main():
    ip, username, password = "192.168.1.10", "admin", "admin"

    sim = kinnova_simulator(init_config="HOME_POSITION", policy="PD_task",
                            step_time=0.001, sim_time=10.0, safety_on=False)

    with DeviceConnection.createTcpConnection(ip, username, password) as router:
        with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
            hardware = torque_controller_hardware(router, router_real_time)

            if not hardware.MoveToHomePosition():
                print("Could not reach Home.")
                return 1

            start_pos = read_tool_xyz(sim, hardware)
            print("start:", start_pos, "target:", TARGET_POS)
            start_pos = read_tool_xyz(sim, hardware)
            print("start:", start_pos, "target:", TARGET_POS)
            base = hardware.base_feedback.base
            print("robot tool xyz at start:", [base.tool_pose_x, base.tool_pose_y, base.tool_pose_z])
            started = time.perf_counter()
            if not move_builtin(hardware, TARGET_POS - start_pos):
                print("Built-in move timed out.")
                return 1
            print(f"move time: {time.perf_counter() - started:.2f} s")

            time.sleep(1.0)   # let the arm settle
            final_pos = read_tool_xyz(sim, hardware)
            print(f"final tool error: {np.linalg.norm(final_pos - TARGET_POS):.4f} m")
            final_pos = read_tool_xyz(sim, hardware)
            print(f"final tool error: {np.linalg.norm(final_pos - TARGET_POS):.4f} m")
            base = hardware.base_feedback.base
            print("robot tool xyz at end:", [base.tool_pose_x, base.tool_pose_y, base.tool_pose_z])

            hardware.MoveToHomePosition()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())