"""Plan a path with RRT* and play it in Meshcat. Does not connect to the robot.

Save this next to test_pose.py (hardware/test codes/), with rrt_star_planner.py in hardware/.
Run it from the project root:

    python '.\\hardware\\test codes\\test_rrt_star.py'
    python '.\\hardware\\test codes\\test_rrt_star.py' --no-view      (plan only, no viewer)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin

HARDWARE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = HARDWARE_DIR.parent
sys.path.insert(0, str(HARDWARE_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from rrt_star_planner import CollisionWorld, plan_to_pose

URDF = PROJECT_ROOT / "Kinnova_pinocchio_sim/robot/urdf/gen3_7dof_vision_robotiq_85.urdf"
TOOL_FRAME = "gripper_tool_frame"
FLOOR_Z_M = 0.06
DT = 0.001

# Kinova's Home position, in degrees.
HOME_DEG = [0.0, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0]

# Example scene: one box standing between Home and the goal. Sizes are full lengths in metres.
BOX_SIZE = [0.10, 0.10, 0.50]
BOX_POSITION = [0.45, 0.20, 0.25]

# Goal for the tool frame. The orientation is kept as it is at Home.
GOAL_POSITION = [0.45, 0.40, 0.25]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", default=str(URDF))
    parser.add_argument("--no-view", action="store_true", help="plan only, do not open Meshcat")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    urdf = Path(args.urdf)
    package_dirs = [urdf.parent, urdf.parent.parent]
    model = pin.buildModelFromUrdf(str(urdf))
    frame = model.getFrameId(TOOL_FRAME)

    world = CollisionWorld(model, urdf, package_dirs, floor_z=FLOOR_Z_M)
    world.add_box("box", BOX_SIZE, BOX_POSITION)
    print(f"Collision geometries: {world.geom.ngeoms}, pairs checked: {len(world.geom.collisionPairs)}")
    if world.ignored_pairs:
        print("Pairs ignored because they touch with the arm straight up:")
        for a, b in world.ignored_pairs:
            print(f"  {a}  /  {b}")

    start = world.space.wrap(np.deg2rad(HOME_DEG))
    if not world.is_free(start):
        print("Home is not allowed in this scene. Colliding pairs (with the planning margin):")
        for a, b in world.colliding_pairs(start):
            print(f"  {a}  /  {b}")
        print("If a pair is a modelling overlap and not a real collision, call "
              "world.disable_pair(name_a, name_b).")
        return 1

    # Time one collision check, since planning time depends on it.
    t0 = time.perf_counter()
    for _ in range(200):
        world.is_free(start)
    print(f"One collision check takes {(time.perf_counter() - t0) / 200 * 1e6:.0f} microseconds.")

    data = model.createData()
    pin.framesForwardKinematics(model, data, world.space.q(start))
    home_rotation = data.oMf[frame].rotation.copy()
    print("Tool at Home:", np.round(data.oMf[frame].translation, 4))

    trajectory = plan_to_pose(model, world, start, GOAL_POSITION, home_rotation, frame, DT,
                              seed=args.seed)

    angles = trajectory["angles"]
    tool = trajectory["tool_pose"][:, :3, 3]
    print(f"Samples: {len(angles)} at {DT * 1000:.0f} ms")
    print(f"Peak joint speed: {np.rad2deg(np.abs(trajectory['velocity']).max()):.1f} deg/s")
    print(f"Peak tool speed: {np.linalg.norm(trajectory['tool_vel'][:, :3], axis=1).max():.3f} m/s")
    print(f"Lowest tool height on the way: {tool[:, 2].min():.3f} m")
    print("Tool at the end:", np.round(tool[-1], 4))

    if args.no_view:
        return 0

    from pinocchio.visualize import MeshcatVisualizer
    collision = pin.buildGeomFromUrdf(model, str(urdf), pin.GeometryType.COLLISION,
                                      package_dirs=[str(d) for d in package_dirs])
    visual = pin.buildGeomFromUrdf(model, str(urdf), pin.GeometryType.VISUAL,
                                   package_dirs=[str(d) for d in package_dirs])
    viz = MeshcatVisualizer(model, collision, visual)
    try:
        try:
            from sim.meshcat_viewer import get_meshcat_viewer
        except ImportError:
            from meshcat_viewer import get_meshcat_viewer
        viewer = get_meshcat_viewer()
        viz.initViewer(viewer=viewer, open=False)
    except ImportError:
        viz.initViewer(open=False)
        viewer = viz.viewer
    viz.loadViewerModel(rootNodeName="rrt_star_plan")

    # Show the box and the floor.
    import meshcat.geometry as g
    import meshcat.transformations as tf
    viewer["rrt_scene/box"].set_object(g.Box(BOX_SIZE), g.MeshLambertMaterial(color=0xcc3333, opacity=0.6))
    viewer["rrt_scene/box"].set_transform(tf.translation_matrix(BOX_POSITION))
    viewer["rrt_scene/floor"].set_object(g.Box([1.5, 1.5, 0.002]),
                                         g.MeshLambertMaterial(color=0x3366cc, opacity=0.3))
    viewer["rrt_scene/floor"].set_transform(tf.translation_matrix([0.0, 0.0, FLOOR_Z_M]))

    print(f"\nOpen Meshcat: {viewer.url()}")
    print("Playing the plan on repeat. Press Ctrl+C to stop.")
    step = 20                                   # show every 20th sample (50 frames a second)
    while True:
        for k in range(0, len(angles), step):
            viz.display(world.space.q(angles[k]))
            time.sleep(step * DT)
        time.sleep(1.0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
    except (RuntimeError, ValueError) as error:
        print(f"\nPlanning failed: {error}")
        raise SystemExit(1)