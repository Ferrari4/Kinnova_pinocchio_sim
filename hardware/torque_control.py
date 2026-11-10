from kortex_api.autogen.client_stubs.ActuatorConfigClientRpc import ActuatorConfigClient
from kortex_api.autogen.client_stubs.ActuatorCyclicClientRpc import ActuatorCyclicClient
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.client_stubs.DeviceConfigClientRpc import DeviceConfigClient
from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
from kortex_api.autogen.messages import Session_pb2, ActuatorConfig_pb2, Base_pb2, BaseCyclic_pb2, Common_pb2
from kortex_api.RouterClient import RouterClientSendOptions

import os
import sys
import time
import threading

class torque_controller_hardware():
    def __init__(self, router, router_real_time):
        # wait time for a new action
        self.ACTION_TIMEOUT_DURATION = 20 
        
        # Create required services
        device_manager = DeviceManagerClient(router)
        self.actuator_config = ActuatorConfigClient(router)
        self.base = BaseClient(router)
        self.base_cyclic = BaseCyclicClient(router_real_time)
        self.base_command = BaseCyclic_pb2.Command()
        self.base_feedback = BaseCyclic_pb2.Feedback()
        self.base_custom_data = BaseCyclic_pb2.CustomData()

        # Detect all devices
        device_handles = device_manager.ReadAllDevices()
        self.actuator_count = self.base.GetActuatorCount().count

        # Only actuators are relevant for this example
        for handle in device_handles.device_handle:
            if handle.device_type == Common_pb2.BIG_ACTUATOR \
            or handle.device_type == Common_pb2.SMALL_ACTUATOR:
                self.base_command.actuators.add()
                self.base_feedback.actuators.add()

        # Change send option to reduce max timeout at 3ms
        # This creates settings for how an API request is sent and how long it waits for a response:
        self.sendOption = RouterClientSendOptions()
        self.sendOption.andForget = False   # Expects a response instead of using “send and forget.”
        self.sendOption.delay_ms = 0        # Requests no added delay before sending.
        self.sendOption.timeout_ms = 3      # Allows up to 3 milliseconds to receive a response.

        self.cyclic_t_end = 30  # Total duration of the thread in seconds. 0 means infinite.
        self.cyclic_thread = None
        self.kill_the_thread = False
        self.already_stopped = False
        self.cyclic_running = False

    @staticmethod
    def SendCallWithRetry(call, retry,  *args):
        i = 0
        arg_out = []
        while i < retry:
            try:
                arg_out = call(*args)
                break
            except:
                i = i + 1
                continue
        if i == retry:
            print("Failed to communicate")
        return arg_out

    def check_for_end_or_abort(self, e):
        def check(notification, e = e):
            print("EVENT : " + \
                Base_pb2.ActionEvent.Name(notification.action_event))
            if notification.action_event == Base_pb2.ACTION_END \
            or notification.action_event == Base_pb2.ACTION_ABORT:
                e.set()
        return check

    def MoveToHomePosition(self):
        # Make sure the arm is in Single Level Servoing mode
        base_servo_mode = Base_pb2.ServoingModeInformation()
        base_servo_mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
        self.base.SetServoingMode(base_servo_mode)
    
        # Move arm to ready position
        print("Moving the arm to a safe position")
        action_type = Base_pb2.RequestedActionType()
        action_type.action_type = Base_pb2.REACH_JOINT_ANGLES
        action_list = self.base.ReadAllActions(action_type)
        action_handle = None
        for action in action_list.action_list:
            if action.name == "Home":
                action_handle = action.handle

        if action_handle == None:
            print("Can't reach safe position. Exiting")
            return False

        e = threading.Event()
        notification_handle = self.base.OnNotificationActionTopic(
            self.check_for_end_or_abort(e),
            Base_pb2.NotificationOptions()
        )

        self.base.ExecuteActionFromReference(action_handle)

        print("Waiting for movement to finish ...")
        finished = e.wait(self.ACTION_TIMEOUT_DURATION)
        self.base.Unsubscribe(notification_handle)

        if finished:
            print("Cartesian movement completed")
        else:
            print("Timeout on action notification wait")
        
        return finished

    def init_controller(self):

        if self.cyclic_running:
            return True
        # Move to Home position first
        if not self.MoveToHomePosition():
            return False
        print("Init Cyclic")
        sys.stdout.flush()

        base_feedback = self.SendCallWithRetry(self.base_cyclic.RefreshFeedback, 3)
        if base_feedback:
            self.base_feedback = base_feedback

            # Initialize every joint's command from measured feedback
            for x in range(self.actuator_count):
                self.base_command.actuators[x].flags = 1
                self.base_command.actuators[x].position = (
                    self.base_feedback.actuators[x].position
                )
                self.base_command.actuators[x].torque_joint = (
                    self.base_feedback.actuators[x].torque
                )

            # Set the arm to low-level servoing
            base_servo_mode = Base_pb2.ServoingModeInformation()
            base_servo_mode.servoing_mode = Base_pb2.LOW_LEVEL_SERVOING
            self.base.SetServoingMode(base_servo_mode)

            # Send the initial command and receive fresh feedback
            self.base_feedback = self.base_cyclic.Refresh(
                self.base_command, 0, self.sendOption
            )

            # Switch every arm actuator to torque mode
            control_mode_message = ActuatorConfig_pb2.ControlModeInformation()
            control_mode_message.control_mode = (
                ActuatorConfig_pb2.ControlMode.Value("TORQUE")
            )

            for x in range(self.actuator_count):
                device_id = x + 1
                self.actuator_config.SetControlMode(
                    control_mode_message, device_id
                )

            # The caller runs the control loop; initialization starts no thread.
            self.kill_the_thread = False
            self.already_stopped = False
            self.cyclic_running = True
            return True

        else:
            print("InitCyclic: failed to communicate")
            return False

    def stop_controller(self):
        print("Stopping the controller...")

        if self.already_stopped:
            return

        # Request shutdown and wait for the cyclic thread to finish
        self.kill_the_thread = True

        if isinstance(self.cyclic_thread, threading.Thread):
            if self.cyclic_thread is threading.current_thread():
                raise RuntimeError(
                    "Call stop_controller() from the main thread."
                )
            if self.cyclic_thread.is_alive():
                self.cyclic_thread.join()

        # Attempt to restore every actuator to position mode
        control_mode_message = ActuatorConfig_pb2.ControlModeInformation()
        control_mode_message.control_mode = (
            ActuatorConfig_pb2.ControlMode.Value("POSITION")
        )

        failed_devices = []

        for x in range(self.actuator_count):
            device_id = x + 1
            try:
                self.actuator_config.SetControlMode(
                    control_mode_message, device_id
                )
            except Exception as error:
                failed_devices.append(device_id)
                print(
                    f"Failed to restore actuator {device_id}: {error}"
                )

        # Do not start a Home movement if restoring a joint failed
        if failed_devices:
            raise RuntimeError(
                f"Could not restore position mode: {failed_devices}"
            )

        # Restore high-level control
        base_servo_mode = Base_pb2.ServoingModeInformation()
        base_servo_mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
        self.base.SetServoingMode(base_servo_mode)

        self.cyclic_running = False
        self.already_stopped = True

        # Execute the saved Home action
        return self.MoveToHomePosition()

    def step_with_torque(self, torques):
        if len(torques) != self.actuator_count:
            raise ValueError("Provide one torque value per actuator.")

        for i in range(self.actuator_count):
            # Keep position command aligned with measured position
            self.base_command.actuators[i].position = (
                self.base_feedback.actuators[i].position
            )
            self.base_command.actuators[i].torque_joint = float(torques[i])

        # Update command identifiers
        self.base_command.frame_id = (
            self.base_command.frame_id + 1
        ) % 65536

        for actuator in self.base_command.actuators:
            actuator.command_id = self.base_command.frame_id

        # Send commands and store the returned feedback
        self.base_feedback = self.base_cyclic.Refresh(
            self.base_command, 0, self.sendOption
        )

        return self.base_feedback

    
