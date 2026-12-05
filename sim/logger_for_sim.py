"""Collect per-step samples and run metadata for the Kinova simulator."""

import hashlib
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pinocchio as pin
from pinocchio import (
    ReferenceFrame,
    computeFrameJacobian,
    computeGeneralizedGravity,
    forwardKinematics,
    framesForwardKinematics,
    getFrameClassicalAcceleration,
    getFrameVelocity,
    updateFramePlacements,
)


def log_parameters(sim, sample_time, tau, acceleration, target_position, tau_requested=None, command_applied=True, *, sample_kind=None):
    # A rejected command has no new applied torque or acceleration. Keep
    # those quantities unavailable; do not pretend a zero command was sent.
    command_valid = tau is not None and acceleration is not None
    if command_valid:
        forwardKinematics(sim.model, sim.log_data, sim.q, sim.v, acceleration)
    else:
        forwardKinematics(sim.model, sim.log_data, sim.q, sim.v)
    updateFramePlacements(sim.model, sim.log_data)
    reference = ReferenceFrame.LOCAL_WORLD_ALIGNED
    tip_velocity = getFrameVelocity(sim.model, sim.log_data, sim.tip_frame, reference).vector.copy()
    tip_acceleration = (getFrameClassicalAcceleration(
        sim.model, sim.log_data, sim.tip_frame, reference).vector.copy()
        if command_valid else np.full(6, np.nan))

    jacobian = computeFrameJacobian(sim.model, sim.log_data, sim.q, sim.tip_frame, reference)
    scaled_jacobian = jacobian.copy()
    scaled_jacobian[:3, :] /= sim.characteristic_length
    sigma_min = float(np.linalg.svd(scaled_jacobian, compute_uv=False)[-1])
    threshold = float(sim.tune[2]) if sim.policy == "PD_task" else sim.singularity_threshold
    singular = sigma_min <= threshold
    if singular:
        sim.singularity_detected = True
        if sim.singularity_time is None:
            sim.singularity_time = float(sample_time)
    gravity = computeGeneralizedGravity(sim.model, sim.log_data, sim.q).copy()

    diagnostics = (getattr(getattr(sim, "safety", None), "last_diagnostics", {})
                   if command_valid else {})
    if sample_kind is None:
        if command_valid:
            sample_kind = "control_step" if command_applied else "final_evaluation"
        else:
            sample_kind = "singularity_stop"

    sim.trajectory.append(dict(time=float(sample_time),
        h_geo=diagnostics.get("h_geo", np.nan),
        H=diagnostics.get("H", np.nan),
        cbf_residual=diagnostics.get("cbf_residual", np.nan),
        wall_time_s=time.perf_counter() - sim.run_started_perf,
        q=sim.joint_angles(sim.q), configuration=sim.q.copy(), v=sim.v.copy(),
        a=acceleration.copy() if command_valid else np.full(sim.model.nv, np.nan),
        tau=tau.copy() if command_valid else np.full(sim.model.nv, np.nan),
        tau_requested=tau_requested.copy() if tau_requested is not None else np.full(sim.model.nv, np.nan),
        gravity=gravity, position=sim.log_data.oMf[sim.tip_frame].translation.copy(),
        tool_pose=sim.log_data.oMf[sim.tip_frame].homogeneous.copy(),
        tip_velocity=tip_velocity, tip_acceleration=tip_acceleration,
        target_position=target_position.copy(), target_tool_pose=sim.goal_tool_pose.copy(),
        target_tool_velocity=sim.goal_tool_vel.copy(),
        target_joint_position=sim.goal_pos.copy() if sim.policy == "PD_joint" else np.full(7, np.nan),
        target_joint_velocity=sim.goal_vel.copy() if sim.policy == "PD_joint" else np.full(7, np.nan),
        command_valid=command_valid, command_applied=command_valid and command_applied,
        sample_kind=sample_kind,
        singularity_detected=singular,
        sigma_min=sigma_min, singularity_threshold=threshold,
        guard_enabled=sim.policy == "PD_task"))


def start_run(sim, goal_pos, goal_vel):
    sim.trajectory = []
    sim.singularity_detected = False
    sim.singularity_time = None
    sim.run_status = "running"
    sim.run_started_perf = time.perf_counter()
    framesForwardKinematics(sim.model, sim.log_data, sim.q)
    sim.run_metadata = dict(
        started_at=datetime.now(ZoneInfo("America/New_York")).isoformat(),
        source="pinocchio_simulation", controller=sim.policy,
        initial_configuration_name=sim.init_config,
        initial_joint_positions_rad=sim.joint_angles(sim.q),
        initial_configuration=sim.q.copy(), initial_joint_velocities_rad_s=sim.v.copy(),
        initial_tool_pose_world=sim.log_data.oMf[sim.tip_frame].homogeneous.copy(),
        physics_step_s=sim.dt, requested_duration_s=sim.sim_time,
        integration_method="semi_implicit_euler", kp=np.asarray(sim.tune[0]).copy(),
        kd=np.asarray(sim.tune[1]).copy(), joint_damping_Nms_per_rad=sim.joint_damping,
        gain_order="linear_xyz_then_angular_xyz" if sim.policy == "PD_task" else "joint_order",
        kp_units="N/m for translation; Nm/rad for rotation" if sim.policy == "PD_task" else "Nm/rad",
        kd_units="Ns/m for translation; Nms/rad for rotation" if sim.policy == "PD_task" else "Nms/rad",
        gravity_compensation=True, gravity_world_m_s2=sim.model.gravity.linear.copy(),
        model_joint_damping=sim.model.damping.copy(), model_joint_friction=sim.model.friction.copy(),
        final_sample_semantics="final_state records the endpoint with no applied torque or acceleration sample",
        singularity_guard_enabled=sim.policy == "PD_task",
        singularity_monitor_enabled=True,
        singularity_threshold=float(sim.tune[2]) if sim.policy == "PD_task" else sim.singularity_threshold,
        jacobian_characteristic_length_m=sim.characteristic_length,
        requested_target_position=np.asarray(goal_pos).copy(),
        requested_target_velocity=np.asarray(goal_vel).copy(),
        controller_target_position=sim.goal_pos.copy(), controller_target_velocity=sim.goal_vel.copy(),
        target_tool_pose_world=sim.goal_tool_pose.copy(),
        target_tool_velocity_world=sim.goal_tool_vel.copy(),
        tip_frame=sim.model.frames[sim.tip_frame].name,
        task_reference="LOCAL_WORLD_ALIGNED", task_vector_order="linear_xyz_angular_xyz",
        joint_names=list(sim.model.names)[1:], nq=sim.model.nq, nv=sim.model.nv,
        torque_limits_Nm=sim.model.effortLimit.copy(),
        velocity_limits_rad_s=sim.model.velocityLimit.copy(),
        position_lower_limits_configuration=sim.model.lowerPositionLimit.copy(),
        position_upper_limits_configuration=sim.model.upperPositionLimit.copy(),
        velocity_limits_enforced=False, torque_limits_enforced=True,
        urdf_path=str(sim.urdf.resolve()), urdf_sha256=hashlib.sha256(sim.urdf.read_bytes()).hexdigest(),
        pinocchio_version=pin.__version__, numpy_version=np.__version__,
        tool_linear_acceleration="classical acceleration of tool origin, world axes",
    )


def finish_run(sim, error=None):
    sim.run_metadata.update(
        run_status=sim.run_status, singularity_detected=sim.singularity_detected,
        singularity_time_s=sim.singularity_time,
        reject_run=sim.singularity_detected or sim.run_status != "completed",
        stop_reason=(str(error) or type(error).__name__) if error is not None else "completed",
        error_type=type(error).__name__ if error is not None else None,
        final_logged_time_s=sim.trajectory[-1]["time"] if sim.trajectory else None,
        wall_duration_s=time.perf_counter() - sim.run_started_perf,
        minimum_sigma_min=min((s["sigma_min"] for s in sim.trajectory), default=None),
        final_configuration=sim.q.copy(), final_joint_velocities_rad_s=sim.v.copy(),
    )
