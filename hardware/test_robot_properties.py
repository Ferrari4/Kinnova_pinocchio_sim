"""Read robot configuration and measured joint states. No URDF or controller."""

from connection import DeviceConnection
from kortex_api.RouterClient import RouterClientSendOptions
from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient


def read_configuration(control, options):
    reads = (
        ('Configured gravity vector (m/s^2, robot base frame)', control.GetGravityVector),
        ('Configured tool: mass in kg, COM in interface-module frame (m), transform angles in deg',
         control.GetToolConfiguration),
        ('Configured payload: mass in kg, COM in tool frame (m)', control.GetPayloadInformation),
    )
    for label, method in reads:
        print(f'\n{label}:')
        try:
            value = method(options=options)
            # Protobuf text omits zero-valued fields; print all scalar/message defaults.
            from google.protobuf.json_format import MessageToJson
            print(MessageToJson(value, including_default_value_fields=True,
                                preserving_proto_field_name=True))
        except Exception as error:
            print(f'  Read unavailable: {type(error).__name__}: {error}')


def main():
    options = RouterClientSendOptions()
    options.timeout_ms = 2000
    try:
        with DeviceConnection.createTcpConnection('192.168.1.10', 'admin', 'admin') as tcp:
            read_configuration(ControlConfigClient(tcp), options)
            with DeviceConnection.createUdpConnection('192.168.1.10', 'admin', 'admin') as udp:
                feedback = BaseCyclicClient(udp).RefreshFeedback(options=options)
                print('\nMeasured joint state (raw Kortex units):')
                print(f"{'Joint':>5} {'Position deg':>14} {'Velocity deg/s':>16} {'Torque Nm':>12} {'Motor current A':>17}")
                for i, actuator in enumerate(feedback.actuators, 1):
                    print(f'{i:>5} {actuator.position:>14.4f} {actuator.velocity:>16.4f} '
                          f'{actuator.torque:>12.4f} {actuator.current_motor:>17.4f}')
                if not feedback.actuators:
                    raise ValueError('No actuator feedback returned.')
                print(f'Base faults: A=0x{feedback.base.fault_bank_a:08X}, '
                      f'B=0x{feedback.base.fault_bank_b:08X}')
        print('\nConnections closed. No controller, mode changes, or movement commands were run.')
        print('Tool/payload properties are stored configuration, not live mass measurements.')
        print('These reads do not return per-link arm masses/COMs or full joint geometry.')
        return 0
    except KeyboardInterrupt:
        print('\nProperty read interrupted.')
        return 130
    except Exception as error:
        print(f'Property read failed: {type(error).__name__}: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
