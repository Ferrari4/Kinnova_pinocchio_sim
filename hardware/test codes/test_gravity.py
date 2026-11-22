"""Read-only comparison of measured joint torque and model gravity torque."""

from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from connection import DeviceConnection
from kortex_api.RouterClient import RouterClientSendOptions
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient


def analyze_snapshot(model, feedback):
    if len(feedback.actuators) != model.nv:
        raise ValueError('Feedback actuator count does not match the model.')
    if feedback.base.fault_bank_a or feedback.base.fault_bank_b:
        raise ValueError('Base reports a fault; read-only comparison stopped.')
    angles = np.zeros(model.nv)
    measured = np.zeros(model.nv)
    speeds = np.zeros(model.nv)
    for i, actuator in enumerate(feedback.actuators):
        name = f'joint_{i + 1}'
        if not model.existJointName(name):
            raise ValueError(f'Model is missing {name}.')
        joint = model.joints[model.getJointId(name)]
        if joint.nv != 1:
            raise ValueError(f'Expected one velocity coordinate for {name}.')
        if actuator.fault_bank_a or actuator.fault_bank_b:
            raise ValueError(f'{name} reports a fault; comparison stopped.')
        angles[joint.idx_v] = (np.deg2rad(actuator.position) + np.pi) % (2 * np.pi) - np.pi
        measured[joint.idx_v] = actuator.torque
        speeds[joint.idx_v] = actuator.velocity
    if not all(np.all(np.isfinite(x)) for x in (angles, measured, speeds)):
        raise ValueError('Feedback contains non-finite values.')
    q = pin.integrate(model, pin.neutral(model), angles)
    gravity = pin.computeGeneralizedGravity(model, model.createData(), q).copy()
    return angles, measured, gravity, speeds


def display_comparison(model, results):
    angles, measured, gravity, speeds = (np.stack(x) for x in zip(*results))
    raw_mean = measured.mean(axis=0)
    g_mean = gravity.mean(axis=0)
    print(f'\nCollected {len(results)} feedback snapshots. Robot connections are closed.')
    print('Model gravity vector (m/s^2):', model.gravity.linear)
    print('Model: robot/urdf/gen3_7dof_vision_robotiq_85.urdf')
    print('Includes the Robotiq 2F-85 model, with fingers fixed open.')
    print('Base is assumed upright, as in the model.')
    print('\nAll torque columns are in Nm. Both sign hypotheses are shown.')
    print(
        f"{'Joint':>9} {'Raw mean':>11} {'Raw std':>10} {'Model g':>11} "
        f"{'Raw - g':>11} {'Raw + g':>11}"
    )
    for i in range(model.nv):
        name = f'joint_{i + 1}'
        j = model.joints[model.getJointId(name)].idx_v
        print(
            f'{name:>9} {raw_mean[j]:>11.4f} {measured[:, j].std():>10.4f} '
            f'{g_mean[j]:>11.4f} {raw_mean[j] - g_mean[j]:>11.4f} '
            f'{raw_mean[j] + g_mean[j]:>11.4f}'
        )
    print(f'\nMaximum measured speed: {np.max(np.abs(speeds)):.4f} deg/s')
    if np.max(np.abs(speeds)) > 0.5:
        print('WARNING: arm was moving; this is not a stationary gravity comparison.')
    for i in range(model.nv):
        name = f'joint_{i + 1}'
        joint = model.joints[model.getJointId(name)]
        if joint.nq == 1:
            a = angles[:, joint.idx_v]
            if np.any(a < model.lowerPositionLimit[joint.idx_q]) or np.any(a > model.upperPositionLimit[joint.idx_q]):
                print(f'WARNING: measured {name} is outside its URDF position limits.')
    print('Residuals are diagnostic differences, not external-contact torque estimates.')
    print('Do not select a torque command sign from one pose alone.')
    print('Unmodeled payload, friction, offsets, and contact can affect this comparison.')


def main():
    ip = '192.168.1.10'
    username = 'admin'
    password = 'admin'
    sample_count = 20
    sample_interval = 0.1

    try:
        model = pin.buildModelFromUrdf(str(
            PROJECT_ROOT / 'robot/urdf/gen3_7dof_vision_robotiq_85.urdf'
        ))
        options = RouterClientSendOptions()
        options.timeout_ms = 2000
        results = []
        print('Read-only gravity check: leave the arm stationary and free of contact.')
        with DeviceConnection.createTcpConnection(ip, username, password) as router:
            count = BaseClient(router).GetActuatorCount(options=options).count
            if count != model.nv:
                raise ValueError('Robot actuator count does not match the model.')
            with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
                cyclic = BaseCyclicClient(router_real_time)
                for sample in range(sample_count):
                    feedback = cyclic.RefreshFeedback(options=options)
                    results.append(analyze_snapshot(model, feedback))
                    if sample + 1 < sample_count:
                        time.sleep(sample_interval)
        display_comparison(model, results)
        return 0
    except KeyboardInterrupt:
        print('\nRead-only gravity check interrupted.')
        return 130
    except Exception as error:
        print(f'\nRead-only gravity check failed: {type(error).__name__}: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
