from multiprocessing import Value
from pathlib import Path
import pinocchio as pin
import numpy as np
import time
import hashlib
from datetime import datetime
from zoneinfo import ZoneInfo

from .lie_cbf_filter import lie_safety_filter
from .get_obs import ObstacleScene, get_obs
from .meshcat_viewer import get_meshcat_viewer

from pinocchio.visualize import MeshcatVisualizer
from pinocchio import (integrate, neutral, difference,framesForwardKinematics, computeGeneralizedGravity, 
forwardKinematics, aba, updateFramePlacements, computeFrameJacobian, ReferenceFrame, SE3, getFrameVelocity,
getFrameClassicalAcceleration, FrameType, buildModelFromUrdf, buildGeomFromUrdf, GeometryType, log3 )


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
            position=[0.45305, 0.12599, 0.44209],
            kind="sphere",
            size=0.03,                  # Radius in metres
            name="test_sphere",
        )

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

    def _task_pd_torque(self, jacobian, error, velocity, target_velocity, gravity,
                   kp, kd, singularity_threshold=1e-3, characteristic_length=1.0):
        
        jacobian = np.asarray(jacobian, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        gravity = np.asarray(gravity, dtype=float)
        
        if jacobian.ndim != 2 or jacobian.shape[0] != 6 or jacobian.shape[1] < 6:
            raise ValueError("Expected a 6 x nv Jacobian with nv >= 6")
        if velocity.shape != (jacobian.shape[1],) or gravity.shape != velocity.shape:
            raise ValueError("Velocity and gravity must have nv entries")
        
        error, target_velocity, kp, kd = [np.asarray(x, dtype=float)
                                        for x in (error, target_velocity, kp, kd)]
        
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

        wrench = kp * error + kd * (target_velocity - jacobian @ velocity)
        damping_torque = -self.joint_damping * velocity
        # Diagnostics for the command's input state; return expression unchanged.
        self.last_torque_components = dict(
            gravity=gravity.copy(),
            proportional=jacobian.T @ (kp * error),
            derivative=jacobian.T @ (kd * (target_velocity - jacobian @ velocity)),
            joint_damping=damping_torque.copy(),
        )

        return jacobian.T @ wrench + gravity + damping_torque

    def configure_controller(self):
        # Store settings once so the starting gains can be recorded accurately.
        self.singularity_threshold = 1e-3
        self.characteristic_length = 1.0
        self.joint_damping = 0.2
        
        if self.policy == "PD_joint":
            self.tune = [1,1,1]

        elif self.policy == "PD_task":
            self.tune = [np.array([200,200,200,5,5,5]),
                         np.array([20,20,20,0.5,0.5,0.5]), self.singularity_threshold]
            
        elif self.policy == "PID_task":
            self.tune = [np.array([200, 200, 200, 20, 20, 20]),
                         np.array([20, 20, 20, 1, 1, 1]), self.singularity_threshold]
            self.ki = np.array([100.0, 100.0, 100.0, 5.0, 5.0, 5.0])    # N/(m s), then Nm/(rad s)
            self.integral = np.zeros(6)                                  # accumulated task error
            self.integral_zone = 0.05                                    # integrate only within 5 cm
            self.integral_max = np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])  # cap on integral force / torque
        else:
            raise ValueError("No valid controller selected")

    def get_intial_joint(self):
        if self.init_config  == "HOME_POSITION":
            return np.array([0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57])

        elif self.init_config  == "RETRACT_POSITION":
            return np.array([0.0, -0.35, 3.14, -2.54, 0.0, -0.87, 1.57])

        elif self.init_config  == "VERTICAL_POSITION":
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def torque_control(self, target, target_velocity):

        if self.policy == "PD_joint":
            kp, kd, _ = self.tune
            q_desired = integrate(self.model, neutral(self.model), target)
            error = difference(self.model, self.q, q_desired)
            velocity_error = target_velocity - self.v
            gravity = computeGeneralizedGravity(self.model, self.data, self.q)
            tau = kp * error + kd * velocity_error + gravity
            self.last_torque_components = dict(
                gravity=gravity.copy(),
                proportional=np.asarray(kp * error).copy(),
                derivative=np.asarray(kd * velocity_error).copy(),
                joint_damping=np.zeros(self.model.nv),
            )
            return tau

        elif self.policy == "PD_task":
            target = np.asarray(target, dtype=float)
            if target.shape != (4, 4):
                raise ValueError("PD_task target must be a 4 x 4 pose matrix")
            target = SE3(target[:3, :3], target[:3, 3])
            
            kp, kd, singularity_threshold = self.tune

            forwardKinematics(self.model, self.data, self.q)
            updateFramePlacements(self.model, self.data)
            current = self.data.oMf[self.tip_frame].copy()
            jacobian = computeFrameJacobian(self.model, self.data, self.q, self.tip_frame,
                ReferenceFrame.LOCAL_WORLD_ALIGNED)

            # Rotation taking current orientation to target, in world axes.
            error = np.r_[target.translation - current.translation,
                          log3(target.rotation @ current.rotation.T)] 
            gravity = computeGeneralizedGravity(self.model, self.data, self.q) 
            tau = self._task_pd_torque(jacobian, error, self.v, target_velocity,
                                 gravity, kp, kd, singularity_threshold,
                                 self.characteristic_length)
            return tau

        elif self.policy == "PID_task":
            target = np.asarray(target, dtype=float)
            if target.shape != (4, 4):
                raise ValueError("PID_task target must be a 4 x 4 pose matrix")
            target = SE3(target[:3, :3], target[:3, 3])

            kp, kd, singularity_threshold = self.tune

            forwardKinematics(self.model, self.data, self.q)
            updateFramePlacements(self.model, self.data)
            current = self.data.oMf[self.tip_frame].copy()
            jacobian = computeFrameJacobian(self.model, self.data, self.q, self.tip_frame,
                ReferenceFrame.LOCAL_WORLD_ALIGNED)

            # Rotation taking current orientation to target, in world axes.
            error = np.r_[target.translation - current.translation,
                          log3(target.rotation @ current.rotation.T)]
            gravity = computeGeneralizedGravity(self.model, self.data, self.q)

            # P and D parts: same as PD_task.
            tau = self._task_pd_torque(jacobian, error, self.v, target_velocity,
                                 gravity, kp, kd, singularity_threshold,
                                 self.characteristic_length)

            # I part: builds up while a steady error remains near the goal.
            if np.linalg.norm(error[:3]) < self.integral_zone:
                limit = self.integral_max / np.maximum(self.ki, 1e-9)
                self.integral = np.clip(self.integral + error * self.dt, -limit, limit)

            return tau + jacobian.T @ (self.ki * self.integral)

        else: 
            raise ValueError("No valid controller selected")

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

    def joint_angles(self, configuration):
        angles = np.empty(self.model.nv)
        for joint in list(self.model.joints)[1:]:
            if joint.nq == 2:
                angles[joint.idx_v] = np.arctan2(configuration[joint.idx_q + 1],
                                                configuration[joint.idx_q])
            else:
                angles[joint.idx_v] = configuration[joint.idx_q]
        return angles

    def log_parameters(self, sample_time, tau, acceleration, target_position, tau_requested=None, command_applied=True):
        # A rejected command has no new applied torque or acceleration. Keep
        # those quantities unavailable; do not pretend a zero command was sent.
        command_valid = tau is not None and acceleration is not None
        if command_valid:
            forwardKinematics(self.model, self.log_data, self.q, self.v, acceleration)
        else:
            forwardKinematics(self.model, self.log_data, self.q, self.v)
        updateFramePlacements(self.model, self.log_data)
        reference = ReferenceFrame.LOCAL_WORLD_ALIGNED
        tip_velocity = getFrameVelocity(self.model, self.log_data, self.tip_frame, reference).vector.copy()
        tip_acceleration = (getFrameClassicalAcceleration(
            self.model, self.log_data, self.tip_frame, reference).vector.copy()
            if command_valid else np.full(6, np.nan))

        jacobian = computeFrameJacobian(self.model, self.log_data, self.q, self.tip_frame, reference)
        scaled_jacobian = jacobian.copy()
        scaled_jacobian[:3, :] /= self.characteristic_length
        sigma_min = float(np.linalg.svd(scaled_jacobian, compute_uv=False)[-1])
        threshold = float(self.tune[2]) if self.policy == "PD_task" else self.singularity_threshold
        singular = sigma_min <= threshold
        if singular:
            self.singularity_detected = True
            if self.singularity_time is None:
                self.singularity_time = float(sample_time)
        gravity = computeGeneralizedGravity(self.model, self.log_data, self.q).copy()

        diagnostics = (getattr(getattr(self, "safety", None), "last_diagnostics", {})
                       if command_valid else {})
        self.trajectory.append(dict(time=float(sample_time),
            h_geo=diagnostics.get("h_geo", np.nan),
            H=diagnostics.get("H", np.nan),
            cbf_residual=diagnostics.get("cbf_residual", np.nan),
            wall_time_s=time.perf_counter() - self.run_started_perf,
            q=self.joint_angles(self.q), configuration=self.q.copy(), v=self.v.copy(),
            a=acceleration.copy() if command_valid else np.full(self.model.nv, np.nan),
            tau=tau.copy() if command_valid else np.full(self.model.nv, np.nan),
            tau_requested=tau_requested.copy() if tau_requested is not None else np.full(self.model.nv, np.nan),
            gravity=gravity, position=self.log_data.oMf[self.tip_frame].translation.copy(),
            tool_pose=self.log_data.oMf[self.tip_frame].homogeneous.copy(),
            tip_velocity=tip_velocity, tip_acceleration=tip_acceleration,
            target_position=target_position.copy(), target_tool_pose=self.goal_tool_pose.copy(),
            target_tool_velocity=self.goal_tool_vel.copy(),
            target_joint_position=self.goal_pos.copy() if self.policy == "PD_joint" else np.full(7, np.nan),
            target_joint_velocity=self.goal_vel.copy() if self.policy == "PD_joint" else np.full(7, np.nan),
            command_valid=command_valid, command_applied=command_valid and command_applied,
            sample_kind=("control_step" if command_applied else "final_evaluation") if command_valid else "singularity_stop",
            singularity_detected=singular,
            sigma_min=sigma_min, singularity_threshold=threshold,
            guard_enabled=self.policy == "PD_task"))

    def start_run(self, goal_pos, goal_vel):
        self.trajectory = []
        self.singularity_detected = False
        self.singularity_time = None
        self.run_status = "running"
        self.run_started_perf = time.perf_counter()
        framesForwardKinematics(self.model, self.log_data, self.q)
        self.run_metadata = dict(
            started_at=datetime.now(ZoneInfo("America/New_York")).isoformat(),
            source="pinocchio_simulation", controller=self.policy,
            initial_configuration_name=self.init_config,
            initial_joint_positions_rad=self.joint_angles(self.q),
            initial_configuration=self.q.copy(), initial_joint_velocities_rad_s=self.v.copy(),
            initial_tool_pose_world=self.log_data.oMf[self.tip_frame].homogeneous.copy(),
            physics_step_s=self.dt, requested_duration_s=self.sim_time,
            integration_method="semi_implicit_euler", kp=np.asarray(self.tune[0]).copy(),
            kd=np.asarray(self.tune[1]).copy(), joint_damping_Nms_per_rad=self.joint_damping,
            gain_order="linear_xyz_then_angular_xyz" if self.policy == "PD_task" else "joint_order",
            kp_units="N/m for translation; Nm/rad for rotation" if self.policy == "PD_task" else "Nm/rad",
            kd_units="Ns/m for translation; Nms/rad for rotation" if self.policy == "PD_task" else "Nms/rad",
            gravity_compensation=True, gravity_world_m_s2=self.model.gravity.linear.copy(),
            model_joint_damping=self.model.damping.copy(), model_joint_friction=self.model.friction.copy(),
            final_sample_semantics="final_evaluation predicts acceleration under evaluated torque; no integration step follows",
            singularity_guard_enabled=self.policy == "PD_task",
            singularity_monitor_enabled=True,
            singularity_threshold=float(self.tune[2]) if self.policy == "PD_task" else self.singularity_threshold,
            jacobian_characteristic_length_m=self.characteristic_length,
            requested_target_position=np.asarray(goal_pos).copy(),
            requested_target_velocity=np.asarray(goal_vel).copy(),
            controller_target_position=self.goal_pos.copy(), controller_target_velocity=self.goal_vel.copy(),
            target_tool_pose_world=self.goal_tool_pose.copy(),
            target_tool_velocity_world=self.goal_tool_vel.copy(),
            tip_frame=self.model.frames[self.tip_frame].name,
            task_reference="LOCAL_WORLD_ALIGNED", task_vector_order="linear_xyz_angular_xyz",
            joint_names=list(self.model.names)[1:], nq=self.model.nq, nv=self.model.nv,
            torque_limits_Nm=self.model.effortLimit.copy(),
            velocity_limits_rad_s=self.model.velocityLimit.copy(),
            position_lower_limits_configuration=self.model.lowerPositionLimit.copy(),
            position_upper_limits_configuration=self.model.upperPositionLimit.copy(),
            velocity_limits_enforced=False, torque_limits_enforced=True,
            urdf_path=str(self.urdf.resolve()), urdf_sha256=hashlib.sha256(self.urdf.read_bytes()).hexdigest(),
            pinocchio_version=pin.__version__, numpy_version=np.__version__,
            tool_linear_acceleration="classical acceleration of tool origin, world axes",
        )

    def finish_run(self, error=None):
        self.run_metadata.update(
            run_status=self.run_status, singularity_detected=self.singularity_detected,
            singularity_time_s=self.singularity_time,
            reject_run=self.singularity_detected or self.run_status != "completed",
            stop_reason=(str(error) or type(error).__name__) if error is not None else "completed",
            error_type=type(error).__name__ if error is not None else None,
            final_logged_time_s=self.trajectory[-1]["time"] if self.trajectory else None,
            wall_duration_s=time.perf_counter() - self.run_started_perf,
            minimum_sigma_min=min((s["sigma_min"] for s in self.trajectory), default=None),
            final_configuration=self.q.copy(), final_joint_velocities_rad_s=self.v.copy(),
        )

    def set_targets(self, target_position, target_velocity, target_orientation=None):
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

        if self.policy == "PD_joint":
            if target_position.shape != (self.model.nv,):
                raise ValueError(f"Joint position target must have {self.model.nv} entries")

            if target_velocity.shape != (self.model.nv,):
                raise ValueError(f"Joint velocity target must have {self.model.nv} entries")

            self.goal_pos = target_position.copy()
            self.goal_vel = target_velocity.copy()

            q_target = integrate(self.model, neutral(self.model), target_position)
            framesForwardKinematics(self.model, self.log_data, q_target)

            jacobian = computeFrameJacobian(
                self.model, self.log_data, q_target, self.tip_frame,
                ReferenceFrame.LOCAL_WORLD_ALIGNED)

            self.goal_tool_pose = self.log_data.oMf[self.tip_frame].homogeneous.copy()
            self.goal_tool_vel = jacobian @ target_velocity

        elif self.policy == "PD_task":
            if target_position.shape != (3,):
                raise ValueError("Task position target must be [x, y, z] in metres")

            if target_velocity.shape != (3,):
                raise ValueError("Task velocity target must be [vx, vy, vz] in m/s")

            framesForwardKinematics(self.model, self.log_data, self.q) # current tool position and orientation
            self.goal_pos = self.log_data.oMf[self.tip_frame].homogeneous.copy() # stores current position and orientation
            self.goal_pos[:3, 3] = target_position.copy() # change only goal pos, keep orientation same as that of intial start
            if target_orientation is not None:
                self.goal_pos[:3, :3] = target_orientation.copy() 

            # The task controller expects [linear; angular] velocity.
            self.goal_vel = np.r_[target_velocity, np.zeros(3)]

            self.goal_tool_pose = self.goal_pos.copy()
            self.goal_tool_vel = self.goal_vel.copy()

        elif self.policy == "PID_task":
            if target_position.shape != (3,):
                raise ValueError("Task position target must be [x, y, z] in metres")

            if target_velocity.shape != (3,):
                raise ValueError("Task velocity target must be [vx, vy, vz] in m/s")

            # Start each new goal with no accumulated integral.
            self.integral = np.zeros(6)

            framesForwardKinematics(self.model, self.log_data, self.q) # current tool position and orientation
            self.goal_pos = self.log_data.oMf[self.tip_frame].homogeneous.copy() # stores current position and orientation
            self.goal_pos[:3, 3] = target_position.copy() # change only goal pos, keep orientation same as that of intial start
            if target_orientation is not None:
                self.goal_pos[:3, :3] = target_orientation.copy() 

            # The task controller expects [linear; angular] velocity.
            self.goal_vel = np.r_[target_velocity, np.zeros(3)]

            self.goal_tool_pose = self.goal_pos.copy()
            self.goal_tool_vel = self.goal_vel.copy()

        else:
            raise ValueError("No valid controller selected")

    def step_robot(self, step, advance=True):
        target_xyz = self.goal_tool_pose[:3, 3]
        try:
            tau_requested = self.torque_control(self.goal_pos, self.goal_vel)
        except SingularityError:
            self.log_parameters(step * self.dt, None, None, target_xyz)
            raise
        
        tau = np.clip(tau_requested, -self.model.effortLimit, self.model.effortLimit)

        # Safety filter
        if self.safety_on:
            tau = self.safety.apply_safety(q=self.q, v=self.v, obstacles=self.obstacles, tau_nominal=tau)
        
        acceleration = aba(self.model, self.data, self.q, self.v, tau).copy()
        # limits check on accleration
        if np.any(np.abs(acceleration) > self.a_max):
            acceleration = np.clip(acceleration, -self.a_max, self.a_max)
            tau = pin.rnea(
                self.model, self.data, self.q, self.v, acceleration
            ).copy()
                
        self.log_parameters(step * self.dt, tau, acceleration, target_xyz, 
                            tau_requested, command_applied=advance)
        
        if advance:
            next_v = self.v + acceleration * self.dt
            next_q = integrate(self.model, self.q, next_v * self.dt)
            self.v = next_v
            self.q = next_q
            self.tau = tau

    def simulate(self, goal_pos, goal_vel, real_time):
        total_time = 0
        self.set_targets(goal_pos, goal_vel)
        self.start_run(goal_pos, goal_vel)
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
                    print(f"Torque appled:{self.tau}")
                    print(f"current xyz [m]:{current.translation}, target xyz [m]:{target_xyz}, step time [ms]:{step_time*1000:.3f}")
                    self.meshcat_viz.display(self.q)

                if real_time:
                    time.sleep(max(0.0, self.dt - (time.perf_counter() - start)))

                total_time += (time.perf_counter() - start)

            self.step_robot(steps, advance=False)  # Record the exact final state.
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
            self.finish_run(error)

        print(f"Total computation time: {total_time:.4f} seconds")

def main():
    sim = None
    try:

        sim = kinnova_simulator(init_config="HOME_POSITION",
                                policy="PD_task",
                                step_time=0.001,
                                sim_time=10.0,
                                safety_on=False)
        
        scene = ObstacleScene(viewer=sim.meshcat_viz.viewer)

        
        input("Open Meshcat, then press Enter to start... ")
        
        joint = sim.get_intial_joint()  # Joint angles in radians
        q = pin.integrate(sim.model, pin.neutral(sim.model), joint)

        pin.forwardKinematics(sim.model, sim.data, q)
        pin.updateFramePlacements(sim.model, sim.data)

        frame_id = sim.model.getFrameId("end_effector_link")
        pose = sim.data.oMf[frame_id]

        position = pose.translation.copy()  # XYZ in meters
        rotation = pose.rotation.copy()     # 3×3 orientation matrix

        print("End-effector XYZ:", position)

        sim.simulate(
            # goal_pos=np.array([0.45, 0.25, 0.45]),
            goal_pos=position,
            goal_vel=np.zeros(3),
            real_time = True
        )
        input("Finished. Press Enter to exit and save data and plots... ")

    except SingularityError as exc:
        print(f"Simulation stopped: {exc}")
    except (EOFError, KeyboardInterrupt):
        pass

    finally:
        if sim is not None and sim.run_metadata:
            # Export first, so plotting failures cannot discard the CSV record.
            from data_logger import save_run
            save_run(sim.trajectory, sim.run_metadata)
            valid_samples = [sample for sample in sim.trajectory if sample["command_valid"]]
            if valid_samples:
                from plot_trajectory import plot_trajectory
                plot_trajectory(valid_samples)


if __name__ == '__main__':
    main()
