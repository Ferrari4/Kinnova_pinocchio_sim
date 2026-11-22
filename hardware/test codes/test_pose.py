"""Display one measured robot pose in Meshcat without commanding movement."""

from pathlib import Path
import sys

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

HARDWARE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = HARDWARE_DIR.parent
sys.path.insert(0, str(HARDWARE_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from connection import DeviceConnection
from sim.meshcat_viewer import get_meshcat_viewer
from test_main import display_feedback
from kortex_api.RouterClient import RouterClientSendOptions
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient


def load_model():
    urdf = PROJECT_ROOT / 'robot/urdf/gen3_7dof_vision_robotiq_85.urdf'
    roots = [str(urdf.parent), str(urdf.parent.parent)]
    model = pin.buildModelFromUrdf(str(urdf))
    collision = pin.buildGeomFromUrdf(
        model, str(urdf), pin.GeometryType.COLLISION, package_dirs=roots
    )
    visual = pin.buildGeomFromUrdf(
        model, str(urdf), pin.GeometryType.VISUAL, package_dirs=roots
    )
    return model, collision, visual


def measured_configuration(model, feedback):
    if len(feedback.actuators) != model.nv:
        raise ValueError('Feedback actuator count does not match the model.')

    angles = np.zeros(model.nv)
    velocities = np.zeros(model.nv)
    print('\nJoint mapping into Pinocchio:')
    print(f"{'Joint':>9} {'Raw deg':>12} {'Signed deg':>12} {'Radians':>12}")
    for i, actuator in enumerate(feedback.actuators):
        name = f'joint_{i + 1}'
        if not model.existJointName(name):
            raise ValueError(f'Model is missing {name}.')
        joint = model.joints[model.getJointId(name)]
        if joint.nv != 1:
            raise ValueError(f'Expected one velocity coordinate for {name}.')
        angle = (np.deg2rad(actuator.position) + np.pi) % (2 * np.pi) - np.pi
        angles[joint.idx_v] = angle
        velocities[joint.idx_v] = np.deg2rad(actuator.velocity)
        print(
            f'{name:>9} {actuator.position:>12.3f} '
            f'{np.rad2deg(angle):>12.3f} {angle:>12.6f}'
        )
        if joint.nq == 1:
            lower = model.lowerPositionLimit[joint.idx_q]
            upper = model.upperPositionLimit[joint.idx_q]
            if not lower <= angle <= upper:
                print(
                    f'  WARNING: measured {name} is outside the URDF range '
                    f'[{np.rad2deg(lower):.3f}, {np.rad2deg(upper):.3f}] deg.'
                )

    if not np.all(np.isfinite(angles)) or not np.all(np.isfinite(velocities)):
        raise ValueError('Hardware feedback contains non-finite values.')
    q = pin.integrate(model, pin.neutral(model), angles)
    return q, velocities


def main():
    ip = '192.168.1.10'
    username = 'admin'
    password = 'admin'

    try:
        model, collision, visual = load_model()
        options = RouterClientSendOptions()
        options.timeout_ms = 2000

        with DeviceConnection.createTcpConnection(ip, username, password) as router:
            count = BaseClient(router).GetActuatorCount(options=options).count
            with DeviceConnection.createUdpConnection(ip, username, password) as router_real_time:
                # Read-only request. No hardware controller is imported or initialized.
                feedback = BaseCyclicClient(router_real_time).RefreshFeedback(options=options)
                if count == 0 or len(feedback.actuators) != count:
                    raise ValueError('Feedback actuator count does not match the robot.')

        print('Robot connections closed. Displaying the captured snapshot only.')
        display_feedback(feedback)
        q, velocities = measured_configuration(model, feedback)
        print('Joint velocities (rad/s):', np.array2string(velocities, precision=5))

        data = model.createData()
        pin.framesForwardKinematics(model, data, q)
        if model.existFrame('end_effector_link'):
            tip = model.getFrameId('end_effector_link')
            print(
                'Model end_effector_link XYZ in model base frame (m):',
                np.array2string(data.oMf[tip].translation, precision=5),
            )

        viewer = get_meshcat_viewer()
        viewer.delete()  # Clear models retained from previous visualization runs.
        viz = MeshcatVisualizer(model, collision, visual)
        viz.initViewer(viewer=viewer, open=False)
        viz.loadViewerModel(rootNodeName='hardware_pose_check')
        viz.display(q)
        print(f'\nOpen Meshcat: {viewer.url()}')
        print('Displayed object: hardware_pose_check')
        print('This is one frozen measured pose, not a live stream.')
        print('Compare the joint bends and wrist orientation with the physical arm.')
        print('Meshcat uses the URDF base frame; rotate the camera to match your view.')
        return 0
    except KeyboardInterrupt:
        print('\nPose check interrupted.')
        return 130
    except Exception as error:
        print(f'\nPose check failed: {type(error).__name__}: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
