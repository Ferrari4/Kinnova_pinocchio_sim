from pathlib import Path
import pinocchio as pin
import numpy as np
import time
import json

from logger_for_sim import start_run, finish_run, log_parameters
from lie_cbf_filter import lie_safety_filter
from get_obs import ObstacleScene, get_obs
from meshcat_viewer import get_meshcat_viewer
from profile_trajectory_gen import make_generator
from csv_writter import save_run
from plot_trajectory import plot_trajectory

from pinocchio.visualize import MeshcatVisualizer
from pinocchio import (integrate, neutral, difference,framesForwardKinematics, computeGeneralizedGravity, 
forwardKinematics, aba, updateFramePlacements, computeFrameJacobian, ReferenceFrame, SE3,FrameType, 
buildModelFromUrdf, buildGeomFromUrdf, GeometryType, log3 )

class SingularityError(RuntimeError):
    """A distinct stop reason so the CSV cannot confuse it with other errors."""
    def __init__(self, sigma_min, threshold):
        super().__init__(f"Singularity guard: scaled sigma_min={sigma_min:.6g} <= "
                         f"threshold={threshold:.6g}")

class kinnova_simulator():
    def __init__ (self, init_config, policy, step_time, sim_time, safety_on): 
        self.urdf = Path(__file__).resolve().parent.parent / "robot" / "urdf" / "gen3_7dof_vision_robotiq_85.urdf"
        self.init_config, self.policy, self.dt, self.sim_time = init_config, policy, step_time, sim_time
        self.model, self.data, self.collision, self.visual = self.load_robot()
        self.log_data = self.model.createData()
        self.trajectory = []
        self.run_metadata = {}
        self.run_status = "not_started"
        self.singularity_detected = False
        self.singularity_time = None
        self.safety_on = safety_on
        self.configure_controller()
        self.meshcat_viz = MeshcatVisualizer(self.model, self.collision, self.visual)
        self.v = np.zeros(self.model.nv)
        self.joint = self.get_intial_joint()
        self.q = integrate(self.model, neutral(self.model), self.joint)
        if not self.model.existFrame("end_effector_link"):
            raise ValueError("The URDF must contain end_effector_link")
        self.tip_frame_flange = self.model.getFrameId("end_effector_link")
        self.tip_frame_finger = self.model.getFrameId("gripper_tool_frame")
        self.tip_frame = self.tip_frame_finger   # the frame the controller steers

        self.visualize_robot(self.get_intial_joint())
        
        scene = ObstacleScene(viewer=self.meshcat_viz.viewer)
        self.obstacles = get_obs(
            scene,
            position=[0.40305, 0.40305, 0.03],
            kind="sphere",
            size=0.03,                  # Radius in metres
            name="test_sphere",
        )
        self.goal_tool_acc = None
        self.v_max, self.a_max = self.model_limit()
        self.safety = lie_safety_filter(model=self.model,
                                        data=self.data,
                                        tip_frame=self.tip_frame,
                                        limits = self.model_limit(),
                                        alpha_e=300.0,
                                        wt=1,
                                        wr=0.0001,
                                        r_obs=0.03,
                                        r_robot=0.03,
                                        r_min=0.01)
        
    def model_limit(self):
        v_max = np.array([1.39, 1.39, 1.39, 1.39, 1.22, 1.22, 1.22])
        a_max = np.array([5.2, 5.2, 5.2, 5.2, 10.0, 10.0, 10.0])
        return v_max, a_max

    def get_intial_joint(self):
        if self.init_config  == "HOME_POSITION":
            return np.array([0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57])

        elif self.init_config  == "RETRACT_POSITION":
            return np.array([0.0, -0.35, 3.14, -2.54, 0.0, -0.87, 1.57])

        elif self.init_config  == "VERTICAL_POSITION":
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def load_robot(self):
        urdf = self.urdf .expanduser().resolve(strict=True)
        model = buildModelFromUrdf(str(urdf))  
        roots = [str(urdf.parent), str(urdf.parent.parent)]
        collision = buildGeomFromUrdf(model, str(urdf), GeometryType.COLLISION, package_dirs=roots)  
        visual = buildGeomFromUrdf(model, str(urdf), GeometryType.VISUAL, package_dirs=roots)  
        print("loaded model: " + model.name)

        return model, model.createData(), collision, visual

    def visualize_robot(self, joint):
        q = integrate(self.model, neutral(self.model), joint)
        viewer = get_meshcat_viewer()
        self.meshcat_viz.initViewer(viewer=viewer, open=False)
        # Clear the previous scene, then reload the robot.
        self.meshcat_viz.viewer.delete()
        self.meshcat_viz.loadViewerModel()
        link_frames = [i for i, frame in enumerate(self.model.frames) if frame.type == FrameType.BODY]
        self.meshcat_viz.displayFrames(
            False,
            frame_ids=link_frames,
            axis_length=0.08,
            axis_width=3,
        )
        self.meshcat_viz.display(self.q)
        self.meshcat_viz.display(q)            # Display the robot at configuration q.
        print(f"Open Meshcat in your browser: {self.meshcat_viz.viewer.url()}")

    def _task_space_torque(self, jacobian, error, velocity, target_velocity, gravity,
                   kp, kd, singularity_threshold=1e-3, characteristic_length=1.0):
        
        jacobian, velocity, gravity, error, target_velocity, kp, kd = (np.asarray(value, dtype=float)
        for value in (jacobian, velocity, gravity, error, target_velocity, kp, kd))
        
        if jacobian.ndim != 2 or jacobian.shape[0] != 6 or jacobian.shape[1] < 6:
            raise ValueError("Expected a 6 x nv Jacobian with nv >= 6")
        if velocity.shape != (jacobian.shape[1],) or gravity.shape != velocity.shape:
            raise ValueError("Velocity and gravity must have nv entries")
        
        if any(x.shape != (6,) for x in (error, target_velocity, kp, kd)):
            raise ValueError("Task error, target velocity, kp and kd need six entries")
        if not all(np.all(np.isfinite(x)) for x in
                (jacobian, velocity, gravity, error, target_velocity, kp, kd)):
            raise ValueError("Controller inputs must be finite")
        if np.any(kp < 0) or np.any(kd < 0):
            raise ValueError("PD gains must be nonnegative")
        if (not np.isfinite(singularity_threshold) or singularity_threshold <= 0 or
                not np.isfinite(characteristic_length) or characteristic_length <= 0):
            raise ValueError("Singularity threshold and characteristic length must be positive")

        # Match the Drake guard: normalize translational rows by a length scale.
        # This controller uses J.T, not J inverse; the guard is a retained policy.
        scaled_jacobian = jacobian.copy()
        scaled_jacobian[:3, :] /= characteristic_length
        sigma_min = np.linalg.svd(scaled_jacobian, compute_uv=False)[-1]
        if sigma_min <= singularity_threshold:
            raise SingularityError(sigma_min, singularity_threshold)

        proportional_wrench = kp * error
        velocity_error = target_velocity - jacobian @ velocity
        derivative_wrench = kd * velocity_error
        damping_torque = -self.joint_damping * velocity

        wrench = proportional_wrench + derivative_wrench
        return jacobian.T @ wrench + gravity + damping_torque

    def get_kinematics(self, values, method="k", q_init=None, max_iter=200, tol=1e-5, damping=1e-6):
        values = np.asarray(values, dtype=float)
        if method == "k":
            assert values.shape == (self.model.nv,), f"expected {self.model.nv} joint angles"
            q = integrate(self.model, neutral(self.model), values)
            forwardKinematics(self.model, self.log_data, q)
            updateFramePlacements(self.model, self.log_data)
            pose = self.log_data.oMf[self.tip_frame]
            return np.r_[pose.translation, pin.rpy.matrixToRpy(pose.rotation)]

        if method == "invk":
            assert values.shape == (6,), "expected 6 values: 3 position, 3 rotation (roll, pitch, yaw)"
            target = SE3(pin.rpy.rpyToMatrix(*values[3:]), values[:3])
            q_start = self.q.copy() if q_init is None else np.asarray(q_init, dtype=float)
            q = q_start.copy()

            for _ in range(max_iter):
                forwardKinematics(self.model, self.log_data, q)
                updateFramePlacements(self.model, self.log_data)
                to_target = self.log_data.oMf[self.tip_frame].actInv(target)
                error = pin.log(to_target).vector            # 6D pose error, tool frame
                if np.linalg.norm(error) < tol:
                    break
                jacobian = computeFrameJacobian(self.model, self.log_data, q, self.tip_frame,
                                                ReferenceFrame.LOCAL)
                step = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + damping * np.eye(6), error)
                q = integrate(self.model, q, step)
            else:
                raise RuntimeError(f"inverse kinematics did not converge (error {np.linalg.norm(error):.3g})")

            if (np.any(q < self.model.lowerPositionLimit - 1e-6) or
                    np.any(q > self.model.upperPositionLimit + 1e-6)):
                raise RuntimeError("inverse kinematics solution is outside the joint limits")

            # Angles measured from the start, so continuous joints take the short way round.
            return self.joint_angles(q_start) + difference(self.model, q_start, q)

        raise ValueError("method must be 'k' or 'invk'")

    def configure_controller(self):
        # Store settings once so the starting gains can be recorded accurately.
        self.singularity_threshold = 1e-3
        self.characteristic_length = 1.0
        self.joint_damping = 0.2
        
        if self.policy == "PD_joint":
            self.tune = [np.array([  1,   1,   1,   1,   1,   1,   1]),
                         
                         np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]), 

                         self.singularity_threshold]

        elif self.policy in ("PD_task", "PID_task"):
            self.tune = [np.array([1,1,1,1,1,1]),
                         
                        np.array([0.5,0.5,0.5,0.5,0.5,0.5]), 

                        self.singularity_threshold]
                
            if self.policy == "PID_task":
                self.ki = np.array([100.0, 100.0, 100.0, 5.0, 5.0, 5.0])    
                self.integral = np.zeros(6)                                  
                self.integral_zone = 0.05 # integrate only within 5 cm
                self.integral_max = np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])  # cap on integral force / torque
        
        elif self.policy in ("PD_Trajectory", "PID_Trajectory"):
            nv = self.model.nv
            omega_n = 2.0 # Frequcy of oscillation
            zeta = 1.0 # Damping factor,  e_ddot + 2 * zeta * omega_n * e_dot + omega_n**2 * e = 0

            self.kp_acc = np.full(nv, omega_n**2)
            self.kd_acc = np.full(nv, 2.0 * zeta * omega_n)
            self.tune = [self.kp_acc, self.kd_acc, self.singularity_threshold]

            if self.policy == "PID_Trajectory":
                self.ki_acc = np.full(nv, 0.5)
                self.integral_acc = np.zeros(nv)
                self.integral_acc_limit = np.full(nv, 0.25)
                self.integral_zone = np.deg2rad(5.0)
                self.pid_position_error = np.zeros(nv)

        else:
            raise ValueError("No valid controller selected")

    def torque_control(self, target, target_velocity):

        if self.policy == "PD_joint":
            kp, kd, _ = self.tune
            q_desired = integrate(self.model, neutral(self.model), target)
            error = difference(self.model, self.q, q_desired)
            velocity_error = target_velocity - self.v
            gravity = computeGeneralizedGravity(self.model, self.data, self.q)
            tau = kp * error + kd * velocity_error + gravity
            return tau

        elif self.policy in ("PD_task", "PID_task"):
            target = np.asarray(target, dtype=float)
            if target.shape != (4, 4):
                raise ValueError("PD_task target must be a 4 x 4 pose matrix")
            kp, kd, singularity_threshold = self.tune
            forwardKinematics(self.model, self.data, self.q)
            updateFramePlacements(self.model, self.data)
            current = self.data.oMf[self.tip_frame].copy()
            jacobian = computeFrameJacobian(self.model, self.data, self.q, self.tip_frame,
                ReferenceFrame.LOCAL_WORLD_ALIGNED)
            # Rotation taking current orientation to target, in world axes.
            position_error = target[:3, 3] - current.translation
            rotation_error = log3(target[:3, :3] @ current.rotation.T)
            error = np.r_[position_error, rotation_error]
            gravity = computeGeneralizedGravity(self.model, self.data, self.q) 
            tau = self._task_space_torque(jacobian, error, self.v, target_velocity,
                                 gravity, kp, kd, singularity_threshold,
                                 self.characteristic_length)
            if self.policy == "PID_task":
                if np.linalg.norm(error[:3]) < self.integral_zone:
                    limit = self.integral_max / np.maximum(self.ki, 1e-9)
                    self.integral = np.clip(self.integral + error * self.dt, -limit, limit)
                return tau + jacobian.T @ (self.ki * self.integral)
            return tau

        elif self.policy in ("PD_Trajectory", "PID_Trajectory"):
            if self.goal_tool_acc is None:
                if not self.policy == "PID_Trajectory":
                    raise ValueError("PD_Trajectory requires a trajectory acceleration")
                a_ref = np.zeros(self.model.nv)
            else:
                a_ref = np.asarray(self.goal_tool_acc, dtype=float)
                if a_ref.shape != (self.model.nv,) or not np.all(np.isfinite(a_ref)):
                    raise ValueError("Acceleration reference must have nv finite entries")

            q_ref = pin.integrate(self.model, pin.neutral(self.model), target)
            position_error = pin.difference(self.model, self.q, q_ref)
            velocity_error = np.asarray(target_velocity) - self.v

            a_cmd = (a_ref + self.kp_acc * position_error + self.kd_acc * velocity_error)

            if self.policy == "PID_Trajectory":
                a_cmd += self.integral_acc
                self.pid_position_error = position_error.copy()
            else:
                self.acceleration_command = a_cmd

            tau = pin.rnea(self.model, self.data, self.q, self.v, a_cmd).copy()

            return tau

        else: 
            raise ValueError("No valid controller selected")

    def joint_angles(self, configuration):
        angles = np.empty(self.model.nv)
        for joint in list(self.model.joints)[1:]:
            if joint.nq == 2:
                angles[joint.idx_v] = np.arctan2(configuration[joint.idx_q + 1],
                                                configuration[joint.idx_q])
            else:
                angles[joint.idx_v] = configuration[joint.idx_q]
        return angles

    def set_targets(self, target_position, target_velocity, target_orientation=None, *, 
                    target_acceleration=None,target_angular_velocity=None):
        
        target_position = np.asarray(target_position, dtype=float)
        target_velocity = np.asarray(target_velocity, dtype=float)

        if not np.all(np.isfinite(target_position)) or not np.all(np.isfinite(target_velocity)):
            raise ValueError("Targets must contain finite values")
        if target_orientation is not None:
            target_orientation = np.asarray(target_orientation, dtype=float)
            if target_orientation.shape != (3, 3):
                raise ValueError("Orientation target must be a 3x3 rotation matrix")
            if not np.allclose(target_orientation @ target_orientation.T, np.eye(3), atol=1e-6) \
                    or np.linalg.det(target_orientation) < 0:
                raise ValueError("Orientation target is not a valid rotation matrix")
            if self.policy == "PD_joint":
                raise ValueError("PD_joint takes joint targets; an orientation target does not apply")

        if target_angular_velocity is not None:
            if self.policy not in ("PD_task", "PID_task"):
                raise ValueError("A tool angular velocity target requires PD_task or PID_task")
            target_angular_velocity = np.asarray(target_angular_velocity, dtype=float)
            if target_angular_velocity.shape != (3,):
                raise ValueError("Angular velocity target must be [wx, wy, wz] in rad/s")
            if not np.all(np.isfinite(target_angular_velocity)):
                raise ValueError("Angular velocity target must contain finite values")

        if self.policy in ("PD_joint", "PD_Trajectory", "PID_Trajectory"):
            if target_position.shape != (self.model.nv,):
                raise ValueError(f"Joint position target must have {self.model.nv} entries")
            if target_velocity.shape != (self.model.nv,):
                raise ValueError(f"Joint velocity target must have {self.model.nv} entries")
            if target_acceleration is not None:
                if self.policy not in ("PD_Trajectory", "PID_Trajectory"):
                    raise ValueError("Joint acceleration targets require a computed-torque policy")

                target_acceleration = np.asarray(target_acceleration, dtype=float)
                if target_acceleration.shape != (self.model.nv,) or not np.all(
                    np.isfinite(target_acceleration)):
                    raise ValueError(f"Joint acceleration target must have {self.model.nv} finite entries")

            self.goal_pos = target_position.copy()
            self.goal_vel = target_velocity.copy()
            q_target = integrate(self.model, neutral(self.model), target_position)
            framesForwardKinematics(self.model, self.log_data, q_target)
            jacobian = computeFrameJacobian(
                self.model, self.log_data, q_target, self.tip_frame,
                ReferenceFrame.LOCAL_WORLD_ALIGNED)
            self.goal_tool_pose = self.log_data.oMf[self.tip_frame].homogeneous.copy()
            self.goal_tool_vel = jacobian @ target_velocity
            if target_acceleration is not None:
                self.goal_tool_acc = target_acceleration.copy()

        elif self.policy in ("PD_task", "PID_task"):
            if target_position.shape != (3,):
                raise ValueError("Task position target must be [x, y, z] in metres")
            if target_velocity.shape != (3,):
                raise ValueError("Task velocity target must be [vx, vy, vz] in m/s")

            if self.policy == "PID_task":
                self.integral = np.zeros(6)
            framesForwardKinematics(self.model, self.log_data, self.q)
            # Use the current tool orientation unless a target orientation is supplied.
            self.goal_pos = self.log_data.oMf[self.tip_frame].homogeneous.copy()
            self.goal_pos[:3, 3] = target_position
            if target_orientation is not None:
                self.goal_pos[:3, :3] = target_orientation
            # Task velocity is [linear; angular], with zero target angular velocity.
            if target_angular_velocity is None:
                target_angular_velocity = np.zeros(3)
            self.goal_vel = np.r_[target_velocity, target_angular_velocity]
            self.goal_tool_pose = self.goal_pos.copy()
            self.goal_tool_vel = self.goal_vel.copy()

        else:
            raise ValueError("No valid controller selected")

    def step_robot(self, step):
        sample_time = step * self.dt
        effort_limit = self.model.effortLimit
        target_xyz = self.goal_tool_pose[:3, 3]

        try:
            tau_requested = self.torque_control(self.goal_pos, self.goal_vel)
        except SingularityError:
            log_parameters(self, sample_time, None, None, target_xyz)
            raise

        if not np.all(np.isfinite(tau_requested)):
            raise RuntimeError("Step rejected: nonfinite torque request")

        
        tau = np.clip(tau_requested, -effort_limit, effort_limit)

        # Leave the CBF filter disabled as in your current block.
        # if self.safety_on:
        #     tau = self.safety.apply_safety(
        #         q=self.q, v=self.v, obstacles=self.obstacles, tau_nominal=tau
        #     )

        if not np.all(np.isfinite(tau)) or np.any(np.abs(tau) > effort_limit):
            raise RuntimeError("Step rejected: invalid final torque")

        acceleration = aba(self.model, self.data, self.q, self.v, tau).copy()
        if not np.all(np.isfinite(acceleration)) or np.any(
            np.abs(acceleration) > self.a_max
        ):
            raise RuntimeError(
            f"Step rejected: joint acceleration limit exceeded "
            f"{np.array2string(acceleration, precision=2, floatmode='fixed', suppress_small=True)}"
        )

        next_v = self.v + acceleration * self.dt
        if np.any(np.abs(next_v) > self.v_max):
            raise RuntimeError(
            f"Step rejected: joint velocity limit exceeded. "
            f"next_v (rad/s) = {np.array2string(next_v, precision=2, floatmode='fixed', suppress_small=True)}"
        )

        next_q = integrate(self.model, self.q, next_v * self.dt)
        for joint in self.model.joints:
            if joint.nq == 1 and joint.nv == 1:
                i = joint.idx_q
                lower = self.model.lowerPositionLimit[i]
                upper = self.model.upperPositionLimit[i]
                if not lower <= next_q[i] <= upper:
                    raise RuntimeError(f"Step rejected: position limit at q[{i}] exceded")

        log_parameters(self, sample_time, tau, acceleration, target_xyz, tau_requested)

        if self.policy == "PID_Trajectory" and np.allclose(
            tau, tau_requested, rtol=1e-9, atol=1e-8):
            near_reference = np.abs(self.pid_position_error) <= self.integral_zone
            self.integral_acc += np.where(near_reference,
                self.ki_acc * self.pid_position_error * self.dt, 0.0,)
            self.integral_acc = np.clip(self.integral_acc, -self.integral_acc_limit, self.integral_acc_limit)

        self.v = next_v
        self.q = next_q
        self.tau = tau

    def simulate_controller(self, goal_pos, goal_vel, real_time, goal_orien=None, goal_rotvel=None):
        total_time = 0
        self.set_targets(target_position=goal_pos, target_velocity=goal_vel,
                         target_orientation=goal_orien, target_angular_velocity=goal_rotvel)
        start_run(self,goal_pos, goal_vel)
        error = None

        try:
            steps = int(self.sim_time / self.dt)
            for step in range(steps):
                start = time.perf_counter()
                self.step_robot(step)

                if step % 20 == 0:
                    framesForwardKinematics(self.model, self.data, self.q)
                    current = self.data.oMf[self.tip_frame]
                    target_xyz = self.goal_tool_pose[:3, 3]
                    step_time = (time.perf_counter() - start)
                    with np.printoptions(precision=3, floatmode="fixed", suppress=True):
                        print(f"Torque applied: {self.tau}")
                        print(
                            f"Current XYZ [m]: {current.translation}, "
                            f"target XYZ [m]: {target_xyz}, "
                            f"step time [ms]: {step_time * 1000:.3f}"
                        )
                    self.meshcat_viz.display(self.q)

                if real_time:
                    time.sleep(max(0.0, self.dt - (time.perf_counter() - start)))

                total_time += (time.perf_counter() - start)

            log_parameters(
                self,
                steps * self.dt,
                tau=None,
                acceleration=None,
                target_position=self.goal_tool_pose[:3, 3],
                command_applied=False,
                sample_kind="final_state",
            )
            self.run_status = "completed"
            self.meshcat_viz.display(self.q)

        except SingularityError as exc:
            error = exc
            self.run_status = "singularity_stop"
            raise
        except (EOFError, KeyboardInterrupt) as exc:
            error = exc
            self.run_status = "interrupted"
            raise
        except Exception as exc:
            error = exc
            self.run_status = "failed"
            raise
        finally:
            finish_run(self,error)

        print(f"Total computation time: {total_time:.4f} seconds")

    def simulate_tracking_controller(self, q_target, duration=None, profile_dt=0.001,
                                    max_jerk=10.0, real_time=False):

        if self.policy not in ("PD_Trajectory","PID_Trajectory",):
            raise ValueError( "tracking_profile_controller requires a computed-torque controller")

        ratio = int(round(profile_dt / self.dt))
        if ratio < 1 or abs(ratio * self.dt - profile_dt) > 1e-9:
            raise ValueError("profile_dt must be a whole multiple of self.dt")

        dofs = self.model.nv
        v_max, a_max = self.model_limit()
        gen = make_generator("quintic", dofs=dofs, dt=profile_dt,
        max_velocity=v_max, max_acceleration=a_max, max_jerk=max_jerk)

        q_target = np.asarray(q_target, dtype=float)
        gen.start(self.joint_angles(self.q), q_target, duration=duration)
        if gen.duration > self.sim_time:
            raise ValueError(f"profile takes {gen.duration:.2f} s but sim_time is {self.sim_time:.2f} s")

        self.set_targets(q_target, np.zeros(dofs))        # final target, for the run record
        start_run(self, q_target, np.zeros(dofs))
        error = None

        try:
            steps = int(self.sim_time / self.dt)
            for step in range(steps):
                start = time.perf_counter()

                if step % ratio == 0:                    # profile tick (slow rate)
                    q_des, qd_des, qdd_des, _ = gen.step()
                    self.set_targets(q_des, qd_des, target_acceleration=qdd_des)
                self.step_robot(step)                     # tracker tick (fast rate)

                if step % 50 == 0:
                    framesForwardKinematics(self.model, self.data, self.q)
                    current = self.data.oMf[self.tip_frame]
                    target_xyz = self.goal_tool_pose[:3, 3]
                    step_time = (time.perf_counter() - start)
                    with np.printoptions(precision=3, floatmode="fixed", suppress=True):
                        print(f"Torque applied: {self.tau}")
                        print(
                            f"Current XYZ [m]: {current.translation}, "
                            f"target XYZ [m]: {target_xyz}, "
                            f"step time [ms]: {step_time * 1000:.3f}"
                        )
                    self.meshcat_viz.display(self.q)
                
                if real_time:
                    time.sleep(max(0.0, self.dt - (time.perf_counter() - start)))

            log_parameters(
                self,
                steps * self.dt,
                tau=None,
                acceleration=None,
                target_position=self.goal_tool_pose[:3, 3],
                command_applied=False,
                sample_kind="final_state",
            )
            self.run_status = "completed"
            self.meshcat_viz.display(self.q)
        except (EOFError, KeyboardInterrupt) as exc:
            error = exc
            self.run_status = "interrupted"
            raise
        except Exception as exc:
            error = exc
            self.run_status = "failed"
            raise
        finally:
            self.goal_tool_acc = None  # plain PD_joint again afterwards
            finish_run(self, error)

        return gen.duration

def main(config):
    policy = config["policy"]
    if policy not in ("PD_task", "PID_task", "PD_joint", "PD_Trajectory", "PID_Trajectory"):
        raise ValueError(f"Unknown policy: {policy}")

    sim = None
    try:
        sim = kinnova_simulator(
            init_config=config["init_config"],
            policy=policy,
            step_time=config["step_time"],
            sim_time=config["sim_time"],
            safety_on=config["safety_on"],
        )
        input("Open Meshcat, then press Enter to start... ")

        if policy in ("PD_task", "PID_task"):
            task = config["task"]

            goal_orien = None
            if task["rpy_deg"] is not None:
                rpy_rad = np.deg2rad(task["rpy_deg"])
                if rpy_rad.shape != (3,) or not np.all(np.isfinite(rpy_rad)):
                    raise ValueError("task.rpy_deg must contain three finite angles [roll, pitch, yaw]")
                goal_orien = pin.rpy.rpyToMatrix(*rpy_rad)

            goal_rotvel = None
            if task["rpy_vel_deg_s"] is not None:
                goal_rotvel = np.deg2rad(task["rpy_vel_deg_s"])
                if goal_rotvel.shape != (3,) or not np.all(np.isfinite(goal_rotvel)):
                    raise ValueError("task.rpy_vel_deg_s must contain three finite values [wx, wy, wz]")

            sim.simulate_controller(
                goal_pos=task["position_m"],
                goal_vel=task["linear_velocity_m_s"],
                goal_orien=goal_orien,
                goal_rotvel=goal_rotvel,
                real_time=config["real_time"],
            )

        elif policy == "PD_joint":
            joint = config["joint"]
            sim.simulate_controller(
                goal_pos=np.deg2rad(joint["position_deg"]),
                goal_vel=np.deg2rad(joint["velocity_deg_s"]),
                real_time=config["real_time"],
            )

        else:
            trajectory = config["trajectory"]
            goal_pose = np.r_[
                trajectory["position_m"],
                np.deg2rad(trajectory["rpy_deg"]),
            ]
            q_goal = sim.get_kinematics(goal_pose, method="invk")
            sim.simulate_tracking_controller(
                q_target=q_goal,
                duration=trajectory["duration_s"],
                real_time=config["real_time"],
            )

        input("Finished. Press Enter to exit and save data and plots... ")

    except SingularityError as exc:
        print(f"Simulation stopped: {exc}")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if sim is not None and sim.run_metadata:
            save_run(sim.trajectory, sim.run_metadata)
            valid_samples = [s for s in sim.trajectory if s["command_valid"]]
            if valid_samples:
                plot_trajectory(valid_samples)


if __name__ == "__main__":
    config_path = Path(__file__).with_name("sim_run.json")
    with config_path.open(encoding="utf-8") as file:
        main(json.load(file))

