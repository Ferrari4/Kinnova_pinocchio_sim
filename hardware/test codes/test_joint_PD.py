"""ACTIVE joint-PD holding test. Running main() sends torque commands.

Uses the simulation's PD_joint calculation at the measured starting target.
Does not request Home. Existing controller and test scripts are not modified.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from connection import DeviceConnection
from torque_control import torque_controller_hardware
from main_sim import kinnova_simulator
from main_hard import update_measured_state
from hardware_recorder import HardwareRunRecorder
from kortex_api.autogen.messages import ActuatorConfig_pb2, Base_pb2

# Experimental next-trial gains, checked in the model but not hardware-validated.
KP = 5.0  # Nm/rad
KD = 2.0  # Nm s/rad
DURATION_S = 2.0
SAMPLE_INTERVAL_S = 0.001
MAX_DRIFT_DEG = 3.0
MAX_SPEED_DEG_S = 10.0
MAX_FEEDBACK_AGE_S = 0.020


def check_state(sim, feedback, *, initial=False):
    if feedback.base.fault_bank_a or feedback.base.fault_bank_b:
        raise RuntimeError(
            f'Base fault: A=0x{feedback.base.fault_bank_a:08X}, '
            f'B=0x{feedback.base.fault_bank_b:08X}'
        )
    for i, actuator in enumerate(feedback.actuators, 1):
        if actuator.fault_bank_a or actuator.fault_bank_b:
            raise RuntimeError(f'Actuator {i} reports a fault.')
    update_measured_state(sim, feedback)
    speed_limit = 0.5 if initial else MAX_SPEED_DEG_S
    if np.max(np.abs(np.rad2deg(sim.v))) > speed_limit:
        raise RuntimeError(f'Measured joint speed exceeds {speed_limit} deg/s.')
    for joint in list(sim.model.joints)[1:]:
        if joint.nq == 1:
            angle = sim.q[joint.idx_q]
            if not (sim.model.lowerPositionLimit[joint.idx_q] <= angle
                    <= sim.model.upperPositionLimit[joint.idx_q]):
                raise RuntimeError('Measured joint position is outside the URDF limits.')


def hold_error(sim):
    desired = pin.integrate(sim.model, pin.neutral(sim.model), sim.goal_pos)
    return pin.difference(sim.model, sim.q, desired)


def calculate_torque(sim):
    # Reuse the existing simulation joint-PD controller, including gravity.
    requested = np.asarray(sim.torque_control(sim.goal_pos, sim.goal_vel), dtype=float)
    if requested.shape != (sim.model.nv,) or not np.all(np.isfinite(requested)):
        raise ValueError('Controller produced invalid torque commands.')
    limited = np.clip(requested, -sim.model.effortLimit, sim.model.effortLimit)
    return requested, limited


def hardware_order(sim, torques):
    return np.array([
        torques[sim.model.joints[sim.model.getJointId(f'joint_{i + 1}')].idx_v]
        for i in range(sim.model.nv)
    ])


def restore_position_mode(hardware, attempted_devices):
    """Restore attempted joints and high-level mode; never execute a Home action."""
    failures = []
    mode = ActuatorConfig_pb2.ControlModeInformation()
    mode.control_mode = ActuatorConfig_pb2.ControlMode.Value('POSITION')
    for device_id in attempted_devices:
        try:
            hardware.actuator_config.SetControlMode(mode, device_id)
        except Exception as error:
            failures.append(f'actuator {device_id}: {error}')
    if failures:
        raise RuntimeError('Position-mode restoration failed: ' + '; '.join(failures))
    servo = Base_pb2.ServoingModeInformation()
    servo.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
    hardware.base.SetServoingMode(servo)
    hardware.cyclic_running = False
    print('Restored position mode and single-level servoing. No Home requested.')


def run_hold(sim, hardware, recorder, started):
    next_cycle = time.monotonic()
    last_feedback_time = next_cycle
    while time.monotonic() - started < DURATION_S:
        if time.monotonic() - last_feedback_time > MAX_FEEDBACK_AGE_S:
            raise RuntimeError('Latest feedback is too old for the next torque command.')
        check_state(sim, hardware.base_feedback)
        drift = np.max(np.abs(np.rad2deg(hold_error(sim))))
        if drift > MAX_DRIFT_DEG:
            raise RuntimeError(f'Hold drift {drift:.3f} deg exceeds {MAX_DRIFT_DEG} deg.')
        requested, torque = calculate_torque(sim)
        command_time = time.monotonic() - started
        recorder.metadata.update(
            last_attempted_command_time_s=command_time,
            last_attempted_command_model_order_Nm=torque.copy(),
            last_exchange_response_received=False,
        )
        feedback = hardware.step_with_torque(hardware_order(sim, torque))
        last_feedback_time = time.monotonic()
        received_time = last_feedback_time - started
        recorder.metadata['last_exchange_response_received'] = True
        check_state(sim, feedback)
        recorder.record(sim, feedback, received_time,
                        tau=torque, requested=requested, command_time=command_time)
        # Include the received sample in the log before checking its hold error.
        drift = np.max(np.abs(np.rad2deg(hold_error(sim))))
        if drift > MAX_DRIFT_DEG:
            raise RuntimeError(f'Hold drift {drift:.3f} deg exceeds {MAX_DRIFT_DEG} deg.')
        next_cycle += SAMPLE_INTERVAL_S
        delay = next_cycle - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_cycle = time.monotonic()
    print('Final joint error (deg):', np.rad2deg(hold_error(sim)))


def main():
    ip, username, password = '192.168.1.10', 'admin', 'admin'
    recorder = None
    print('ACTIVE joint-PD hold test: sends torque commands when run.')
    print(f'Gains: kp={KP} Nm/rad, kd={KD} Nm s/rad; duration={DURATION_S} s.')
    print('No Home movement is requested. Start stationary, clear of contact.')
    try:
        # Model/viewer construction happens before enabling hardware torque mode.
        sim = kinnova_simulator(
            init_config='HOME_POSITION', policy='PD_joint',
            step_time=SAMPLE_INTERVAL_S, sim_time=DURATION_S, safety_on=False,
        )
        sim.tune = [KP, KD, sim.tune[2]]
        expected_urdf = PROJECT_ROOT / 'robot/urdf/gen3_7dof_vision_robotiq_85.urdf'
        if Path(sim.urdf).resolve() != expected_urdf.resolve():
            raise RuntimeError('Controller is not using the combined arm-and-gripper URDF.')

        with DeviceConnection.createTcpConnection(ip, username, password) as router:
            with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
                hardware = torque_controller_hardware(router, router_real_time)
                if hardware.actuator_count != sim.model.nv:
                    raise ValueError('Hardware actuator count does not match the model.')
                current_mode = hardware.base.GetServoingMode()
                if current_mode.servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
                    raise RuntimeError('Start this test in single-level servoing mode.')
                feedback = hardware.base_cyclic.RefreshFeedback()
                hardware.base_feedback = feedback
                check_state(sim, feedback, initial=True)
                # Capture once. Never move this target with subsequent feedback.
                sim.set_targets(sim.joint_angles(sim.q).copy(), np.zeros(sim.model.nv))
                print('Fixed joint target (deg):', np.rad2deg(sim.goal_pos))
                sim.meshcat_viz.display(sim.q)
                recorder = HardwareRunRecorder(sim)
                recorder.metadata.update(
                    test='joint_PD_current_pose_hold', target_joint_position_rad=sim.goal_pos.copy(),
                    max_drift_deg=MAX_DRIFT_DEG, max_speed_deg_s=MAX_SPEED_DEG_S,
                    max_feedback_age_s=MAX_FEEDBACK_AGE_S, automatic_home=False,
                )
                started = time.monotonic()
                recorder.record(sim, feedback, 0.)
                attempted_devices = []
                low_level_requested = False
                try:
                    # Prepare current-position commands and controller-computed
                    # gravity torque, not sign-reversed raw sensor torque.
                    requested, torque = calculate_torque(sim)
                    for i in range(hardware.actuator_count):
                        hardware.base_command.actuators[i].flags = 1
                        hardware.base_command.actuators[i].position = feedback.actuators[i].position
                    servo = Base_pb2.ServoingModeInformation()
                    servo.servoing_mode = Base_pb2.LOW_LEVEL_SERVOING
                    low_level_requested = True
                    hardware.base.SetServoingMode(servo)
                    hardware.step_with_torque(hardware_order(sim, torque))
                    mode = ActuatorConfig_pb2.ControlModeInformation()
                    mode.control_mode = ActuatorConfig_pb2.ControlMode.Value('TORQUE')
                    for i in range(hardware.actuator_count):
                        device_id = i + 1  # Same Gen3 arm-ID convention as the existing controller.
                        # Include attempted switches in cleanup even if a reply is lost.
                        attempted_devices.append(device_id)
                        hardware.actuator_config.SetControlMode(mode, device_id)
                        feedback = hardware.step_with_torque(hardware_order(sim, torque))
                        check_state(sim, feedback)
                        if np.max(np.abs(np.rad2deg(hold_error(sim)))) > MAX_DRIFT_DEG:
                            raise RuntimeError('Excessive drift while enabling torque control.')
                    hardware.cyclic_running = True
                    run_hold(sim, hardware, recorder, started)
                    recorder.finish('completed')
                except KeyboardInterrupt as error:
                    recorder.finish('interrupted', error)
                    print('\nHold interrupted.')
                    return 130
                except Exception as error:
                    recorder.finish('failed', error)
                    raise
                finally:
                    if low_level_requested:
                        try:
                            restore_position_mode(hardware, attempted_devices)
                        except BaseException as error:
                            recorder.finish('cleanup_failed', error)
                            raise
        return 0
    except Exception as error:
        print(f'Joint-PD test stopped: {type(error).__name__}: {error}')
        return 1
    finally:
        # Connections are closed and control-mode restoration was attempted
        # before any CSV writing or plot generation.
        if recorder is not None:
            try:
                recorder.save()
            except Exception as error:
                print(f'Recording save failed: {type(error).__name__}: {error}')


if __name__ == '__main__':
    raise SystemExit(main())
