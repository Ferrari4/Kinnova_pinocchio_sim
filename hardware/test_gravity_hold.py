"""Gravity compensation diagnostic. Default: read-only torque comparison.

--active: one-second gravity-only hold at the current pose, with no Home,
no proportional correction, no damping and no automatic fault clearing.
Only g(q) from the combined fixed-open gripper URDF is commanded.
Drift/speed/time checks stop the test; they are not certified safety functions.
Existing hardware transport and recorder are reused; main_sim is not imported.
"""

from pathlib import Path
import sys
import argparse
import time

import numpy as np
import pinocchio as pin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from connection import DeviceConnection
from torque_control import torque_controller_hardware
from hardware_recorder import HardwareRunRecorder
from kortex_api.autogen.messages import ActuatorConfig_pb2, Base_pb2

DURATION_S = 1.0
SAMPLE_INTERVAL_S = 0.001
MAX_DRIFT_DEG = 1.0
MAX_SPEED_DEG_S = 5.0
MAX_FEEDBACK_AGE_S = 0.020


class GravityModel:
    """Measured-state model and recorder adapter; no simulation controller/viewer."""
    def __init__(self):
        self.urdf = PROJECT_ROOT / 'robot/urdf/gen3_7dof_vision_robotiq_85.urdf'
        self.model = pin.buildModelFromUrdf(str(self.urdf))
        self.data = self.model.createData()
        self.log_data = self.model.createData()
        if self.model.nv != 7 or not self.model.existFrame('end_effector_link'):
            raise ValueError('Expected the fixed-base seven-joint arm/gripper model.')
        self.tip_frame = self.model.getFrameId('end_effector_link')
        self.policy = 'gravity_only'
        self.tune = [0.0, 0.0]
        self.joint_damping = 0.0
        self.singularity_threshold = 0.0
        self.dt, self.sim_time = SAMPLE_INTERVAL_S, DURATION_S
        self.q = pin.neutral(self.model)
        self.v = np.zeros(self.model.nv)
        self.goal_tool_pose = np.eye(4)
        self.goal_tool_vel = np.zeros(6)

    def joint_angles(self, q):
        angles = np.zeros(self.model.nv)
        for joint in list(self.model.joints)[1:]:
            if joint.nv != 1:
                raise ValueError('Expected one-DOF arm joints.')
            angles[joint.idx_v] = (
                np.arctan2(q[joint.idx_q + 1], q[joint.idx_q])
                if joint.nq == 2 else q[joint.idx_q]
            )
        return angles

    def capture_reference(self):
        self.goal_pos = self.joint_angles(self.q).copy()
        self.goal_vel = np.zeros(self.model.nv)
        pin.framesForwardKinematics(self.model, self.data, self.q)
        self.goal_tool_pose = self.data.oMf[self.tip_frame].homogeneous.copy()


def update_measured_state(sim, feedback):
    if len(feedback.actuators) != sim.model.nv:
        raise ValueError('Feedback actuator count does not match the model.')
    angles = np.zeros(sim.model.nv)
    velocities = np.zeros(sim.model.nv)
    for i, actuator in enumerate(feedback.actuators, 1):
        name = f'joint_{i}'
        if not sim.model.existJointName(name):
            raise ValueError(f'Missing {name}.')
        joint = sim.model.joints[sim.model.getJointId(name)]
        if joint.nv != 1:
            raise ValueError(f'Expected one-DOF {name}.')
        angles[joint.idx_v] = (np.deg2rad(actuator.position) + np.pi) % (2*np.pi) - np.pi
        velocities[joint.idx_v] = np.deg2rad(actuator.velocity)
    if not np.all(np.isfinite(angles)) or not np.all(np.isfinite(velocities)):
        raise ValueError('Feedback contains non-finite joint states.')
    sim.q = pin.integrate(sim.model, pin.neutral(sim.model), angles)
    sim.v = velocities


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
    # Recompute gravity from the latest measured q. No P, D or integral term.
    torque = pin.computeGeneralizedGravity(sim.model, sim.data, sim.q).copy()
    if torque.shape != (sim.model.nv,) or not np.all(np.isfinite(torque)):
        raise ValueError('Model produced invalid gravity torque.')
    limits = sim.model.effortLimit
    if not np.all(np.isfinite(limits)) or np.any(limits <= 0):
        raise ValueError('Invalid model effort limits.')
    if np.any(np.abs(torque) > limits):
        raise RuntimeError('Gravity exceeds model torque limits; test refused, not clipped.')
    sim.last_torque_components = dict(
        gravity=torque.copy(), proportional=np.zeros(sim.model.nv),
        derivative=np.zeros(sim.model.nv), joint_damping=np.zeros(sim.model.nv),
    )
    return torque.copy(), torque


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
    servo = Base_pb2.ServoingModeInformation()
    servo.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
    try:
        hardware.base.SetServoingMode(servo)
    except Exception as error:
        failures.append(f'single-level servoing: {error}')
    if failures:
        raise RuntimeError('Mode restoration failed: ' + '; '.join(failures))
    hardware.cyclic_running = False
    print('Restored position mode and single-level servoing. No Home requested.')


def run_hold(sim, hardware, recorder, started, observation_started):
    next_cycle = time.monotonic()
    next_status = next_cycle
    last_feedback_time = next_cycle
    while time.monotonic() - observation_started < DURATION_S:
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
        if last_feedback_time >= next_status:
            print(f'[t={received_time:.3f}s] gravity Nm: '
                  f'{np.round(hardware_order(sim, torque), 3)}; '
                  f'max drift={drift:.3f} deg', flush=True)
            next_status = last_feedback_time + 0.25
        next_cycle += SAMPLE_INTERVAL_S
        delay = next_cycle - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_cycle = time.monotonic()
    print('Final reference - measured joint angle (deg):', np.rad2deg(hold_error(sim)))


def run_active():
    ip, username, password = '192.168.1.10', 'admin', 'admin'
    recorder = None
    print('ACTIVE GRAVITY-ONLY test: sends g(q), with no PD correction.')
    print(f'Duration={DURATION_S}s, drift stop={MAX_DRIFT_DEG}deg, speed stop={MAX_SPEED_DEG_S}deg/s.')
    print('No Home requested. Start stationary, free of contact, with no extra payload.')
    try:
        sim = GravityModel()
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
                sim.capture_reference()
                print('Drift reference (deg):', np.rad2deg(sim.goal_pos))
                recorder = HardwareRunRecorder(sim)
                recorder.metadata.update(
                    test='gravity_only_current_pose_hold', target_joint_position_rad=sim.goal_pos.copy(),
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
                    command_time = time.monotonic() - started
                    feedback = hardware.step_with_torque(hardware_order(sim, torque))
                    check_state(sim, feedback)
                    recorder.record(sim, feedback, time.monotonic() - started,
                                    tau=torque, requested=requested, command_time=command_time)
                    mode = ActuatorConfig_pb2.ControlModeInformation()
                    mode.control_mode = ActuatorConfig_pb2.ControlMode.Value('TORQUE')
                    for i in range(hardware.actuator_count):
                        device_id = i + 1  # Same Gen3 arm-ID convention as the existing controller.
                        # Include attempted switches in cleanup even if a reply is lost.
                        attempted_devices.append(device_id)
                        hardware.actuator_config.SetControlMode(mode, device_id)
                        requested, torque = calculate_torque(sim)
                        command_time = time.monotonic() - started
                        feedback = hardware.step_with_torque(hardware_order(sim, torque))
                        check_state(sim, feedback)
                        recorder.record(sim, feedback, time.monotonic() - started,
                                        tau=torque, requested=requested, command_time=command_time)
                        if np.max(np.abs(np.rad2deg(hold_error(sim)))) > MAX_DRIFT_DEG:
                            raise RuntimeError('Excessive drift while enabling torque control.')
                    hardware.cyclic_running = True
                    # Start the observation interval after all mode switches.
                    elapsed = time.monotonic() - started
                    recorder.metadata['torque_mode_enabled_time_s'] = elapsed
                    observation_started = time.monotonic()
                    run_hold(sim, hardware, recorder, started, observation_started)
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
        print(f'Gravity-only test stopped: {type(error).__name__}: {error}')
        return 1
    finally:
        # Connections are closed and control-mode restoration was attempted
        # before any CSV writing or plot generation.
        if recorder is not None:
            try:
                recorder.save()
            except Exception as error:
                print(f'Recording save failed: {type(error).__name__}: {error}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active', action='store_true',
                        help='Send gravity-only torque for one second; otherwise read-only.')
    args = parser.parse_args()
    if not args.active:
        from test_gravity import main as read_only_main
        return read_only_main()
    return run_active()


if __name__ == '__main__':
    raise SystemExit(main())
