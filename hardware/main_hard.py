from pathlib import Path
import sys
import time
import pinocchio as pin

# Allow running this file directly from the hardware directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from connection import DeviceConnection
from torque_control import torque_controller_hardware
from main_sim import kinnova_simulator, SingularityError
from hardware_recorder import HardwareRunRecorder


STATUS_INTERVAL_S = 0.5  # Print twice per second using actual elapsed time.

def update_measured_state(sim, feedback):
    """Map Gen3 actuator order into the Pinocchio model's coordinates."""
    if len(feedback.actuators) != sim.model.nv:
        raise ValueError("Hardware actuator count does not match the model.")

    angles = np.zeros(sim.model.nv)
    velocities = np.zeros(sim.model.nv)
    for i, actuator in enumerate(feedback.actuators):
        name = f"joint_{i + 1}"
        if not sim.model.existJointName(name):
            raise ValueError(f"Model is missing {name}.")
        joint = sim.model.joints[sim.model.getJointId(name)]
        if joint.nv != 1:
            raise ValueError(f"Expected one velocity coordinate for {name}.")

        # Kortex reports degrees; Pinocchio uses radians. Signed angles
        # recover negative revolute-joint positions reported near 360 degrees.
        angle = np.deg2rad(actuator.position)
        angles[joint.idx_v] = (angle + np.pi) % (2 * np.pi) - np.pi
        velocities[joint.idx_v] = np.deg2rad(actuator.velocity)

    if not np.all(np.isfinite(angles)) or not np.all(np.isfinite(velocities)):
        raise ValueError("Hardware feedback contains non-finite values.")

    # Continuous joints use cos/sin configuration entries, not one raw angle.
    sim.q = pin.integrate(sim.model, pin.neutral(sim.model), angles)
    sim.v = velocities


def report_control_status(sim, command_torques, elapsed, feedback=None):
    """Print the last sent command and errors from its returned joint feedback."""
    pin.framesForwardKinematics(sim.model, sim.log_data, sim.q)
    pose = sim.log_data.oMf[sim.tip_frame]
    error_xyz = sim.goal_tool_pose[:3, 3] - pose.translation
    lines = [
        f"\n[t={elapsed:.3f} s] Sent torque J1..J7 (Nm): "
        + np.array2string(np.asarray(command_torques), precision=3, suppress_small=True),
        "  Goal - measured-state FK XYZ (mm): "
        + np.array2string(error_xyz * 1000, precision=2, suppress_small=True)
        + f"; norm={np.linalg.norm(error_xyz) * 1000:.2f} mm",
    ]
    state_indices = [
        sim.model.joints[sim.model.getJointId(f'joint_{i+1}')].idx_v
        for i in range(sim.model.nv)
    ]
    model_angles = sim.joint_angles(sim.q)[state_indices]
    model_degrees = np.rad2deg(model_angles)
    model_speed = np.rad2deg(sim.v[state_indices])
    def vector(values):
        return np.array2string(np.asarray(values), precision=4, suppress_small=True)
    lines.append("  Model state J1..J7 (rad): " + vector(model_angles))
    lines.append("  Model state J1..J7 (deg): " + vector(model_degrees))
    lines.append("  Model velocity J1..J7 (deg/s): " + vector(model_speed))
    if feedback is not None:
        if len(feedback.actuators) != sim.model.nv:
            raise ValueError('Feedback actuator count does not match status display.')
        raw_degrees = np.array([a.position for a in feedback.actuators])
        signed_degrees = (raw_degrees + 180.) % 360. - 180.
        hardware_speed = np.array([a.velocity for a in feedback.actuators])
        difference = (model_degrees - signed_degrees + 180.) % 360. - 180.
        lines.append("  Hardware raw J1..J7 (deg): " + vector(raw_degrees))
        lines.append("  Hardware signed J1..J7 (deg): " + vector(signed_degrees))
        lines.append("  Model - hardware angle (wrapped deg): " + vector(difference))
        lines.append("  Hardware velocity J1..J7 (deg/s): " + vector(hardware_speed))
        lines.append("  Model - hardware velocity (deg/s): " + vector(model_speed - hardware_speed))
        lines.append("  Model state is converted from this same hardware feedback, not independently simulated.")
    components = getattr(sim, 'last_torque_components', None)
    if components is not None:
        indices = [
            sim.model.joints[sim.model.getJointId(f'joint_{i+1}')].idx_v
            for i in range(sim.model.nv)
        ]
        labels = (
            ('gravity', 'Gravity'),
            ('proportional', 'Proportional correction'),
            ('derivative', 'Velocity-error damping'),
            ('joint_damping', 'Extra joint damping'),
        )
        for key, label in labels:
            values = np.asarray(components[key])[indices]
            lines.append(f"  {label} J1..J7 (Nm): "
                         + np.array2string(values, precision=3, suppress_small=True))
        requested = sum(np.asarray(components[key]) for key, _ in labels)[indices]
        clipping = np.asarray(command_torques) - requested
        if np.any(np.abs(clipping) > 1e-9):
            lines.append("  Torque-limit adjustment J1..J7 (Nm): "
                         + np.array2string(clipping, precision=3, suppress_small=True))
        lines.append("  Components use the command-input state; errors above use returned feedback.")
    if sim.policy == 'PD_joint':
        desired = pin.integrate(sim.model, pin.neutral(sim.model), sim.goal_pos)
        joint_error = pin.difference(sim.model, sim.q, desired)
        ordered_error = np.array([
            joint_error[sim.model.joints[sim.model.getJointId(f'joint_{i+1}')].idx_v]
            for i in range(sim.model.nv)
        ])
        lines.append("  Joint goal - measured J1..J7 (deg): "
                     + np.array2string(np.rad2deg(ordered_error), precision=3))
    else:
        rotation_error = pin.log3(sim.goal_tool_pose[:3, :3] @ pose.rotation.T)
        lines.append(f"  Orientation error norm: {np.rad2deg(np.linalg.norm(rotation_error)):.2f} deg")
    print("\n".join(lines), flush=True)


def report_final_position(sim, feedback):
    """Report the last measured endpoint before cleanup can request Home."""
    update_measured_state(sim, feedback)
    pin.framesForwardKinematics(sim.model, sim.data, sim.q)
    measured_xyz = sim.data.oMf[sim.tip_frame].translation.copy()
    target_xyz = sim.goal_tool_pose[:3, 3]
    error = measured_xyz - target_xyz
    print("\nFinal received state BEFORE cleanup/Home:")
    print("Target end-effector XYZ (m):", np.array2string(target_xyz, precision=5))
    print("Measured-state model end-effector XYZ (m):", np.array2string(measured_xyz, precision=5))
    print("Position error XYZ (m):", np.array2string(error, precision=5))
    print(f"Position error norm: {np.linalg.norm(error) * 1000:.2f} mm")
    base = feedback.base
    print(
        "Robot-reported tool XYZ (m): "
        f"[{base.tool_pose_x:.5f}, {base.tool_pose_y:.5f}, {base.tool_pose_z:.5f}]"
    )
    print("Model coordinates use its base frame; tool coordinates use the robot base frame.")
    print("The configured robot tool point may differ from the model end_effector_link.")


def main():
    ip = "192.168.1.10"
    username = "admin"
    password = "admin"

    with DeviceConnection.createTcpConnection(ip, username, password) as router:
        with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
            hardware = torque_controller_hardware(router, router_real_time)
            recorder = None

            try:
                try :
                    sim = kinnova_simulator(init_config="HOME_POSITION",
                        policy="PD_task",
                        step_time=0.001,
                        sim_time=10.0,
                        safety_on=False)
                    
                    goal_pos=np.array([0.45, 0.25, 0.45])
                    goal_vel=np.zeros(3)
                    
                    if hardware.actuator_count != sim.model.nv:
                        raise ValueError("Hardware actuator count does not match the model.")

                    # Prepare the model/viewer before enabling hardware torque mode.
                    if not hardware.init_controller():
                        print("Hardware initialization failed.")
                        return 1

                    update_measured_state(sim, hardware.base_feedback)
                    # Hold the measured starting orientation, not simulated Home.
                    sim.set_targets(goal_pos, goal_vel)
                    recorder = HardwareRunRecorder(sim)
                    run_started = time.monotonic()
                    recorder.record(sim, hardware.base_feedback, 0.0)
                    next_cycle = time.monotonic()
                    next_status_time = 0.0
                    last_command_torques = None
                   
                    for step in range(int(round(sim.sim_time / sim.dt))):
                        update_measured_state(sim, hardware.base_feedback)
                        target_xyz = sim.goal_tool_pose[:3, 3]
                        tau_nominal = sim.torque_control(sim.goal_pos, sim.goal_vel)

                        tau = np.clip(tau_nominal, -sim.model.effortLimit, sim.model.effortLimit)

                        if tau.shape != (sim.model.nv,) or not np.all(np.isfinite(tau)):
                            raise ValueError("Controller produced invalid torque commands.")
                        if np.any(np.abs(tau) > sim.model.effortLimit + 1e-9):
                            raise ValueError("Commanded torque exceeds model torque limits.")

                        # Send torques in hardware joint_1 ... joint_n order.
                        command_torques = np.array([
                            tau[sim.model.joints[
                                sim.model.getJointId(f"joint_{i + 1}")
                            ].idx_v]
                            for i in range(hardware.actuator_count)
                        ])
                        command_time = time.monotonic() - run_started
                        # Preserve the last attempt even if the response times out.
                        recorder.metadata.update(
                            last_attempted_command_time_s=command_time,
                            last_attempted_command_model_order_Nm=tau.copy(),
                            last_exchange_response_received=False,
                        )
                        feedback = hardware.step_with_torque(command_torques)
                        last_command_torques = command_torques.copy()
                        received_time = time.monotonic() - run_started
                        recorder.metadata['last_exchange_response_received'] = True
                        update_measured_state(sim, feedback)
                        recorder.record(
                            sim, feedback, received_time,
                            tau=tau, requested=tau_nominal, command_time=command_time,
                        )

                        if received_time >= next_status_time:
                            report_control_status(sim, command_torques, received_time, feedback=feedback)
                            next_status_time = received_time + STATUS_INTERVAL_S

                        # Best-effort pacing; Python does not guarantee 1 kHz.
                        next_cycle += sim.dt
                        delay = next_cycle - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                        else:
                            # Avoid issuing a burst of commands after an overrun.
                            next_cycle = time.monotonic()

                    if last_command_torques is not None:
                        report_control_status(sim, last_command_torques, received_time, feedback=hardware.base_feedback)
                    report_final_position(sim, hardware.base_feedback)
                    recorder.finish('completed')

                except SingularityError as exc:
                    if recorder is not None:
                        recorder.finish('singularity_stop', exc)
                    print(f"Controller stopped: {exc}")
                except (EOFError, KeyboardInterrupt) as exc:
                    if recorder is not None:
                        recorder.finish('interrupted', exc)
                except Exception as exc:
                    if recorder is not None:
                        recorder.finish('failed', exc)
                    raise    


            except KeyboardInterrupt:
                print("Controller interrupted.")
            finally:
                # Restore hardware modes before doing any CSV or plotting work.
                try:
                    hardware.stop_controller()
                except BaseException as exc:
                    if recorder is not None:
                        recorder.finish('cleanup_failed', exc)
                    raise
                finally:
                    if recorder is not None:
                        try:
                            recorder.save()
                        except Exception as exc:
                            print(f"Hardware recording save failed: {type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
