"""Read one hardware feedback snapshot; no motion or control-mode commands."""

from datetime import datetime

from connection import DeviceConnection
from kortex_api.RouterClient import RouterClientSendOptions
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient


def display_feedback(feedback):
    print(f"\nFeedback snapshot: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"Arm voltage: {feedback.base.arm_voltage:.2f} V")
    print(
        "Robot-reported tool XYZ in robot base frame (m): "
        f"[{feedback.base.tool_pose_x:.5f}, "
        f"{feedback.base.tool_pose_y:.5f}, "
        f"{feedback.base.tool_pose_z:.5f}]"
    )
    print("Tool point follows the robot configuration; it may differ from the URDF tip.")
    print(
        f"Base faults: A=0x{feedback.base.fault_bank_a:08X} "
        f"B=0x{feedback.base.fault_bank_b:08X}"
    )
    print()
    print(
        f"{'Joint':>5} {'Position (deg)':>15} {'Velocity (deg/s)':>18} "
        f"{'Torque (Nm)':>13} {'Fault A':>10} {'Fault B':>10}"
    )
    for i, actuator in enumerate(feedback.actuators, start=1):
        print(
            f"{i:>5} {actuator.position:>15.3f} {actuator.velocity:>18.3f} "
            f"{actuator.torque:>13.3f} "
            f"0x{actuator.fault_bank_a:08X} 0x{actuator.fault_bank_b:08X}"
        )
    print("\nPositions are raw Kortex degrees; torque is measured joint torque.")
    print("\nRaw measured IMU linear acceleration (m/s^2, sensor axes):")
    print(
        "  Base: "
        f"[{feedback.base.imu_acceleration_x:.5f}, "
        f"{feedback.base.imu_acceleration_y:.5f}, "
        f"{feedback.base.imu_acceleration_z:.5f}]"
    )
    if feedback.HasField("interconnect"):
        wrist = feedback.interconnect
        print(
            "  Wrist/interconnect: "
            f"[{wrist.imu_acceleration_x:.5f}, "
            f"{wrist.imu_acceleration_y:.5f}, "
            f"{wrist.imu_acceleration_z:.5f}]"
        )
    else:
        print("  Wrist/interconnect: no feedback message received.")
    print("IMU values are not joint angular accelerations; no gravity removal is applied here.")


def main():
    ip = "192.168.1.10"
    username = "admin"
    password = "admin"

    # A diagnostic timeout, independent of the controller's 3 ms timeout.
    options = RouterClientSendOptions()
    options.timeout_ms = 2000

    try:
        with DeviceConnection.createTcpConnection(ip, username, password) as router:
            base = BaseClient(router)
            actuator_count = base.GetActuatorCount(options=options).count
            print(f"TCP connected. Robot reports {actuator_count} arm actuators.")

            with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
                cyclic = BaseCyclicClient(router_real_time)
                # Read feedback only: never call Refresh() or RefreshCommand().
                feedback = cyclic.RefreshFeedback(options=options)
                if actuator_count == 0 or len(feedback.actuators) != actuator_count:
                    raise ValueError("Feedback actuator count does not match the robot.")
                print("UDP feedback received.")
                display_feedback(feedback)

        print("\nConnections closed. Read-only test completed.")
        return 0
    except KeyboardInterrupt:
        print("\nRead-only test interrupted.")
        return 130
    except Exception as error:
        print(f"\nRead-only test failed: {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
