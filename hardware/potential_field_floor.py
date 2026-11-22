"""Potential-field helpers for the task controller, built on the Pinocchio model.

Two pieces, both meant to be added to the existing controller rather than replace it:

  capped_goal            - limits how far ahead of the tool the goal is placed, so the pull
                           toward a distant goal stays bounded (the capped attraction).
  floor_repulsion_torque - joint torque that pushes the arm up when chosen points on it get
                           close to the floor (the repulsion).

Neither function talks to the robot. They only read sim.model and sim.q.
"""

import numpy as np
import pinocchio as pin

# Points on the arm that are pushed away from the floor. Names not in the model are skipped.
FLOOR_FRAMES = (
    "gripper_tool_frame",
    "gripper_left_inner_finger_pad",
    "gripper_right_inner_finger_pad",
    "end_effector_link",
    "spherical_wrist_2_link",
    "spherical_wrist_1_link",
    "forearm_link",
)


def capped_goal(current_pos, final_pos, max_distance):
    """Goal position at most max_distance (m) from the tool, on the line toward final_pos.

    Far from the target, the controller sees a fixed-size error instead of the full distance.
    Within max_distance of the target, it returns the target itself.
    """
    current_pos = np.asarray(current_pos, dtype=float)
    final_pos = np.asarray(final_pos, dtype=float)
    offset = final_pos - current_pos
    distance = np.linalg.norm(offset)
    if distance <= max_distance:
        return final_pos.copy()
    return current_pos + offset * (max_distance / distance)


def floor_repulsion_torque(sim, floor_z, influence=0.10, gain=0.002, max_force=15.0,
                           frame_names=FLOOR_FRAMES):
    """Joint torque (indexed like sim.v) that pushes the arm up, away from the floor.

    floor_z:   height (m) of the surface the arm must stay above.
    influence: the push starts when a point is within this distance (m) above floor_z.
    gain:      strength of the push (Khatib repulsion gain).
    max_force: cap (N) on the upward force applied at any one point. Points that are
               close together (tool frame and finger pads) each add their own push.

    Returns zeros when every point is higher than floor_z + influence.
    """
    model = sim.model
    if not hasattr(sim, "pf_data"):
        # Own data object, so this never disturbs the controller's sim.data.
        sim.pf_data = model.createData()
        sim.pf_frames = [model.getFrameId(name) for name in frame_names if model.existFrame(name)]
    data = sim.pf_data

    pin.framesForwardKinematics(model, data, sim.q)

    torque = np.zeros(model.nv)
    jacobians_ready = False
    for frame in sim.pf_frames:
        clearance = data.oMf[frame].translation[2] - floor_z
        if clearance >= influence:
            continue

        # Khatib repulsion: zero at the edge of the influence zone, growing toward the floor.
        clearance = max(clearance, 1e-3)
        force_z = gain * (1.0 / clearance - 1.0 / influence) / clearance**2
        force_z = min(force_z, max_force)

        if not jacobians_ready:
            pin.computeJointJacobians(model, data, sim.q)
            jacobians_ready = True
        jacobian = pin.getFrameJacobian(model, data, frame, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        torque += jacobian[2] * force_z   # J^T applied to a force along +z

    return torque