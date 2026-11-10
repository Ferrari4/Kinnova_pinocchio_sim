"""Read the configured gripper type and reported position/speed; no motion."""

from connection import DeviceConnection
from kortex_api.RouterClient import RouterClientSendOptions
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.messages import Base_pb2, ProductConfiguration_pb2


def main():
    ip = '192.168.1.10'
    username = 'admin'
    password = 'admin'
    options = RouterClientSendOptions()
    options.timeout_ms = 2000

    try:
        with DeviceConnection.createTcpConnection(ip, username, password) as router:
            base = BaseClient(router)
            config = base.GetProductConfiguration(options=options)
            print(
                'Configured gripper:',
                ProductConfiguration_pb2.EndEffectorType.Name(config.end_effector_type),
            )

            # This mode selects which measurement to READ; it changes no mode
            # on the robot and sends no gripper command.
            request = Base_pb2.GripperRequest()
            request.mode = Base_pb2.GRIPPER_POSITION
            position = base.GetMeasuredGripperMovement(request, options=options)
            if not position.finger:
                raise ValueError('Robot returned no gripper position channels.')

            print(f'\nReported position channels: {len(position.finger)}')
            print('Position scale: approximately 0 = open, 1 = closed.')
            for finger in position.finger:
                print(
                    f'  Channel {finger.finger_identifier}: '
                    f'position={finger.value:.6f} '
                    f'({100 * finger.value:.2f}% of normalized closing scale)'
                )

            # Speed is a separate read and may be unsupported on some firmware.
            request.mode = Base_pb2.GRIPPER_SPEED
            try:
                speed = base.GetMeasuredGripperMovement(request, options=options)
                print('\nReported speed (raw SDK values):')
                if not speed.finger:
                    print('  No speed channels returned.')
                for finger in speed.finger:
                    print(f'  Channel {finger.finger_identifier}: speed={finger.value:.6f}')
            except Exception as error:
                print(f'\nSpeed feedback unavailable: {type(error).__name__}: {error}')

        print('\nConnection closed. Read-only gripper test completed.')
        print('These are gripper channels, not independent angles for every URDF finger joint.')
        print('Normalized position has not been converted into jaw width or joint radians.')
        return 0
    except KeyboardInterrupt:
        print('\nRead-only gripper test interrupted.')
        return 130
    except Exception as error:
        print(f'\nRead-only gripper test failed: {type(error).__name__}: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
