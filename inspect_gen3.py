#!/usr/bin/env python3
"""First Pinocchio exercise: inspect a fixed-base Gen3, optionally show Meshcat.

Run from any directory. Defaults to robot/urdf beside this script.
No controller, simulator, collision filtering, or CBF is run here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pinocchio as pin


DEFAULT_URDF = Path(__file__).resolve().parent / 'robot/urdf/gen3_7dof_vision_drake.urdf'


def load_robot(urdf: Path):
    """Library adapter: load fixed-base dynamics, collision and visual models.

    Omitting a root joint keeps base_link fixed at the world origin. The
    geometry search root is the URDF directory, resolving ../meshes/*.obj.
    Model holds parameters; Data holds the results of library algorithms.
    """
    urdf = urdf.expanduser().resolve(strict=True)
    model = pin.buildModelFromUrdf(str(urdf))
    roots = [str(urdf.parent), str(urdf.parent.parent)]
    collision = pin.buildGeomFromUrdf(
        model, str(urdf), pin.GeometryType.COLLISION, package_dirs=roots)
    visual = pin.buildGeomFromUrdf(
        model, str(urdf), pin.GeometryType.VISUAL, package_dirs=roots)
    return model, model.createData(), collision, visual


def configuration_from_degrees(model, degrees):
    """Convert physical joint angles to Pinocchio's configuration manifold.

    A seven-angle vector lives in the tangent space (nv=7). Integrating it
    from neutral creates q (nq=11), including the continuous-joint cos/sin
    entries. This is a coordinate conversion, not a simulation time step.
    """
    if model.nv != 7 or any(j.nv != 1 for j in list(model.joints)[1:]):
        raise ValueError('Expected a fixed-base arm with seven one-DoF joints.')
    angles = np.asarray(degrees, dtype=float)
    if angles.shape != (7,) or not np.all(np.isfinite(angles)):
        raise ValueError('Provide exactly seven finite joint angles in degrees.')
    q = pin.integrate(model, pin.neutral(model), np.deg2rad(angles))
    for jid in range(1, model.njoints):
        joint = model.joints[jid]
        if joint.nq == 1:
            k = joint.idx_q
            if not model.lowerPositionLimit[k] <= q[k] <= model.upperPositionLimit[k]:
                raise ValueError(f'{model.names[jid]} exceeds its URDF position limits.')
    return q


def report(model, data, collision, visual, q, frame_name):
    """Evaluate library quantities and print their meanings and units."""
    if not model.existFrame(frame_name):
        raise ValueError(f'Unknown frame {frame_name!r}; choose a frame listed in the URDF.')
    fid = model.getFrameId(frame_name)
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    # Copy outputs from Data: subsequent algorithms may reuse its buffers.
    pose = data.oMf[fid].copy()
    jacobian = pin.computeFrameJacobian(
        model, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).copy()
    mass_matrix = pin.crba(model, data, q).copy()
    gravity = pin.computeGeneralizedGravity(model, data, q).copy()
    com = pin.centerOfMass(model, data, q).copy()
    eigs = np.linalg.eigvalsh(mass_matrix)
    if not np.all(np.isfinite(mass_matrix)) or eigs.min() <= 0:
        raise RuntimeError('The joint-space mass matrix must be finite and positive definite.')

    print('\n=== MODEL ===')
    print(f'Name: {model.name} | Pinocchio: {pin.__version__}')
    print('Base: fixed (no free-flyer); world coincides with base_link')
    print(f'nq = {model.nq}: configuration storage entries')
    print(f'nv = {model.nv}: independent joint velocities / actuator torques')
    print(f'njoints = {model.njoints}: includes fictitious universe joint 0')
    print(f'nframes = {model.nframes}: named joint, link and sensor frames')
    print(f'Gravity in world [m/s^2]: {model.gravity.linear}')
    print(f'Moving-link mass [kg]: {sum(i.mass for i in list(model.inertias)[1:]):.4f}')
    print(f'Fixed-base mass [kg]: {model.inertias[0].mass:.4f} (excluded from moving CoM)')
    print(f'Total model mass [kg]: {sum(i.mass for i in model.inertias):.4f}')

    print('\n=== JOINTS ===')
    print('q indices address configuration storage; v indices address joint speed/torque.')
    for jid in range(1, model.njoints):
        j = model.joints[jid]
        qs, vs = slice(j.idx_q, j.idx_q + j.nq), slice(j.idx_v, j.idx_v + j.nv)
        if j.nq == 2:
            limit = 'continuous: q stores [cos(theta), sin(theta)]'
        else:
            limits = np.rad2deg([model.lowerPositionLimit[j.idx_q],
                                model.upperPositionLimit[j.idx_q]])
            limit = f'angle limits [deg] = {limits}'
        print(f'{jid}: {model.names[jid]} | parent = {model.names[model.parents[jid]]}')
        print(f'   {j.shortname()} | q[{qs.start}:{qs.stop}], v[{vs.start}:{vs.stop}]')
        print(f'   {limit}')
        print(f'   speed limit [rad/s] = {model.velocityLimit[vs]}; '
              f'effort limit [N m] = {model.effortLimit[vs]}')
    print(f'\nSelected q ({model.nq} entries):\n{q}')
    print('Use pin.neutral(model), not np.zeros(nq), for the zero-angle configuration.')

    print('\n=== FRAMES ===')
    print('Fixed joints create frames but do not add independent joint coordinates.')
    for i, frame in enumerate(model.frames):
        print(f'{i:2}: {frame.name:26} {str(frame.type):12} '
              f'parent joint = {model.names[frame.parentJoint]}')

    print('\n=== GEOMETRY ===')
    for label, geom_model in [('Visual', visual), ('Collision', collision)]:
        print(f'{label}: {geom_model.ngeoms} objects')
        for geom in geom_model.geometryObjects:
            print(f'   {geom.name}: {geom.meshPath}')
            if geom.meshPath and not Path(geom.meshPath).is_file():
                raise FileNotFoundError(geom.meshPath)
    print(f'Configured collision pairs: {len(collision.collisionPairs)}')
    print('Geometry loading does not check collisions. Pair selection and Coal queries come later.')

    print(f'\n=== KINEMATICS AT {frame_name} ===')
    print(f'World position [m]:\n{pose.translation}')
    print(f'Rotation (columns = frame axes expressed in world):\n{pose.rotation}')
    print(f'World-from-frame homogeneous transform:\n{pose.homogeneous}')
    print(f'Jacobian J ({jacobian.shape[0]} x {jacobian.shape[1]}), LOCAL_WORLD_ALIGNED:')
    print('Rows 0:3 = linear velocity at frame origin; rows 3:6 = angular velocity.')
    print('Both expressed in world axes. Frame velocity = J @ joint_velocity.')
    print(jacobian)
    print(f'Jacobian rank (pose dependent): {np.linalg.matrix_rank(jacobian)}')

    print('\n=== DYNAMICS ===')
    print(f'Joint-space mass matrix M(q), {mass_matrix.shape}:\n{mass_matrix}')
    print(f'Smallest mass-matrix eigenvalue: {eigs.min():.6g}')
    print(f'Gravity compensation torque g(q) [N m]:\n{gravity}')
    print(f'Moving-link center of mass in world [m]:\n{com}')
    print('Equation: M(q) @ acceleration + c(q, velocity) + g(q) = torque')
    print('At rest, torque = g(q) balances gravity in this ideal model.')
    print('\nPASS: model, meshes, forward kinematics, Jacobian and dynamics evaluated.')


def show_robot(model, collision, visual, q):
    """Optional library adapter: publish a static pose to a local Meshcat server."""
    from pinocchio.visualize import MeshcatVisualizer
    viewer = MeshcatVisualizer(model, collision, visual)
    viewer.initViewer(open=False)
    viewer.loadViewerModel(rootNodeName='gen3')
    viewer.display(q)
    print(f'\nMeshcat: {viewer.viewer.url()}')
    print('Open that URL in a browser. The robot is static; no physics is running.')
    try:
        input('Press Enter here to finish... ')
    except (EOFError, KeyboardInterrupt):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, default=DEFAULT_URDF)
    parser.add_argument('--q-deg', type=float, nargs=7, default=[0.] * 7,
                        metavar=('Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7'))
    parser.add_argument('--frame', default='end_effector_link')
    parser.add_argument('--visualize', action='store_true', help='Show the selected pose in Meshcat')
    args = parser.parse_args()
    np.set_printoptions(precision=5, suppress=True, linewidth=120)
    print(f'URDF: {args.urdf.expanduser().resolve()}')
    try:
        model, data, collision, visual = load_robot(args.urdf)
        q = configuration_from_degrees(model, args.q_deg)
        report(model, data, collision, visual, q, args.frame)
        if args.visualize:
            show_robot(model, collision, visual, q)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
