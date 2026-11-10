import numpy as np
import pinocchio as pin


class SingularityError(RuntimeError):
    def __init__(self, sigma_min, threshold):
        super().__init__(
            f'Singularity guard: scaled sigma_min={sigma_min:.6g} <= '
            f'threshold={threshold}'
        )


def pd_task_torque(
    model, data, tip_frame, q, v, target_pose, target_velocity,
    kp=(50., 50., 50., 2., 2., 2.),
    kd=(20., 20., 20., 0.5, 0.5, 0.5),
    joint_damping=0.2,
    singularity_threshold=1e-3,
    characteristic_length=1.0,
):

    q, v, target_pose, target_velocity, kp, kd = (
        np.asarray(value, dtype=float)
        for value in (q, v, target_pose, target_velocity, kp, kd)
    )
    if q.shape != (model.nq,) or v.shape != (model.nv,):
        raise ValueError('q/v must match model.nq/model.nv.')
    if target_pose.shape != (4, 4):
        raise ValueError('Target pose must be a 4 x 4 matrix.')
    if any(value.shape != (6,) for value in (target_velocity, kp, kd)):
        raise ValueError('Target velocity, kp and kd need six entries.')
    if not all(np.all(np.isfinite(value)) for value in
               (q, v, target_pose, target_velocity, kp, kd)):
        raise ValueError('Controller inputs must be finite.')
    if np.any(kp < 0) or np.any(kd < 0):
        raise ValueError('PD gains must be nonnegative.')
    if (not np.isfinite(singularity_threshold) or singularity_threshold <= 0
            or not np.isfinite(characteristic_length) or characteristic_length <= 0
            or not np.isfinite(joint_damping) or joint_damping < 0):
        raise ValueError('Threshold/length must be positive; joint damping nonnegative.')
    if not 0 <= tip_frame < model.nframes:
        raise ValueError('Invalid end-effector frame ID.')

    target = pin.SE3(target_pose[:3, :3], target_pose[:3, 3])
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    current = data.oMf[tip_frame].copy()
    jacobian = pin.computeFrameJacobian(
        model, data, q, tip_frame, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )
    if jacobian.shape != (6, model.nv) or model.nv < 6:
        raise ValueError('Expected a 6 x nv Jacobian with nv >= 6.')
    error = np.r_[
        target.translation - current.translation,
        pin.log3(target.rotation @ current.rotation.T),
    ]
    gravity = pin.computeGeneralizedGravity(model, data, q)

    scaled_jacobian = jacobian.copy()
    scaled_jacobian[:3, :] /= characteristic_length
    sigma_min = np.linalg.svd(scaled_jacobian, compute_uv=False)[-1]
    if sigma_min <= singularity_threshold:
        raise SingularityError(sigma_min, singularity_threshold)

    wrench = kp * error + kd * (target_velocity - jacobian @ v)
    return jacobian.T @ wrench + gravity - joint_damping * v
