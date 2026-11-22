"""Joint-space RRT* planner for the Kinova Gen3, built on the Pinocchio model.

Nothing in this file talks to the robot. It plans on the model only.

Pieces:
  CollisionWorld     - collision checks with the URDF collision meshes: arm against itself,
                       against a floor, and against obstacles you add.
  solve_ik           - joint angles that put a model frame at a tool pose.
  RRTStar            - the planner. Works on 7 joint angles in radians.
  build_trajectory   - turns the planned path into a smooth, timed trajectory, with the
                       tool pose and tool velocity at every control step.
  plan_to_pose       - runs all of the above for a start configuration and a goal pose.

Joint angles here are always "7 angles in radians, indexed like sim.v", the same form
update_data_sim builds before calling pin.integrate.
"""

import time

import numpy as np
import pinocchio as pin

try:                      # Pinocchio 3 and later
    import coal as fcl
except ImportError:       # Pinocchio 2
    import hppfcl as fcl


# --------------------------------------------------------------------------------------
# Joint-angle helpers
# --------------------------------------------------------------------------------------

class JointSpace:
    """The 7 joint angles: limits, wrap-around for continuous joints, distances."""

    def __init__(self, model):
        self.model = model
        self.n = model.nv
        self.continuous = np.zeros(self.n, dtype=bool)
        self.lower = np.full(self.n, -np.pi)
        self.upper = np.full(self.n, np.pi)
        for joint_id in range(1, model.njoints):
            joint = model.joints[joint_id]
            if joint.nv != 1:
                raise ValueError("Only single-axis joints are supported.")
            if joint.nq == 2:          # continuous joint, stored as cos/sin
                self.continuous[joint.idx_v] = True
            else:
                self.lower[joint.idx_v] = model.lowerPositionLimit[joint.idx_q]
                self.upper[joint.idx_v] = model.upperPositionLimit[joint.idx_q]

    def q(self, angles):
        """Pinocchio configuration for a set of joint angles."""
        return pin.integrate(self.model, pin.neutral(self.model), np.asarray(angles, dtype=float))

    def wrap(self, angles):
        """Bring continuous joints into -pi..pi."""
        angles = np.array(angles, dtype=float)
        c = self.continuous
        angles[..., c] = (angles[..., c] + np.pi) % (2 * np.pi) - np.pi
        return angles

    def diff(self, a, b):
        """b - a, taking the short way round on continuous joints."""
        d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        c = self.continuous
        d[..., c] = (d[..., c] + np.pi) % (2 * np.pi) - np.pi
        return d

    def distance(self, a, b):
        return np.linalg.norm(self.diff(a, b), axis=-1)

    def within_limits(self, angles, tolerance=1e-9):
        angles = self.wrap(angles)
        return bool(np.all(angles >= self.lower - tolerance) and np.all(angles <= self.upper + tolerance))

    def sample(self, rng):
        return rng.uniform(self.lower, self.upper)


# --------------------------------------------------------------------------------------
# Collision checking
# --------------------------------------------------------------------------------------

def _geometry_object(name, parent_joint, geometry, placement):
    """Build a GeometryObject on any Pinocchio version (the argument order changed)."""
    try:
        return pin.GeometryObject(name, parent_joint, 0, placement, geometry)
    except Exception:
        return pin.GeometryObject(name, 0, parent_joint, geometry, placement)


class CollisionWorld:
    """Collision checks using the URDF collision meshes.

    Checked pairs:
      - arm link against arm link, except links that share a joint, links on neighbouring
        joints, and pairs that already touch in the reference pose (arm straight up);
      - arm against the floor (links from floor_from_joint outward);
      - arm against every obstacle added with add_box / add_sphere / add_cylinder.

    margin (m) is extra clearance kept from the floor and obstacles while planning. The
    finished trajectory is then verified against the true shapes (exact=True).
    """

    def __init__(self, model, urdf_path, package_dirs, floor_z=None, margin=0.02,
                 floor_from_joint="joint_3"):
        self.model = model
        self.space = JointSpace(model)
        self.data = model.createData()
        self.margin = float(margin)
        self.geom = pin.buildGeomFromUrdf(model, str(urdf_path), pin.GeometryType.COLLISION,
                                          package_dirs=[str(d) for d in package_dirs])
        self.robot_geoms = list(range(self.geom.ngeoms))
        self.obstacle_geoms = set()
        self.ignored_pairs = []

        # Arm against itself.
        for i in self.robot_geoms:
            for j in self.robot_geoms[i + 1:]:
                ji = self.geom.geometryObjects[i].parentJoint
                jj = self.geom.geometryObjects[j].parentJoint
                if ji == jj or model.parents[ji] == jj or model.parents[jj] == ji:
                    continue
                self.geom.addCollisionPair(pin.CollisionPair(i, j))
        self._rebuild()

        # Pairs that touch with the arm straight up are modelling overlaps, not real collisions.
        for name_a, name_b in self.colliding_pairs(np.zeros(model.nv)):
            self.disable_pair(name_a, name_b, rebuild=False)
        self._rebuild()

        if floor_z is not None:
            first = model.getJointId(floor_from_joint)
            thickness = 1.0
            placement = pin.SE3(np.eye(3), np.array([0.0, 0.0, floor_z - thickness / 2]))
            self._add_obstacle("floor", fcl.Box(6.0, 6.0, thickness), placement, min_joint=first)

    # -- building the world ------------------------------------------------------------

    def _rebuild(self):
        self.geom_data = pin.GeometryData(self.geom)         # planning: with margin
        self.geom_data_exact = pin.GeometryData(self.geom)   # verification: true shapes
        if self.margin > 0.0:
            for k, pair in enumerate(self.geom.collisionPairs):
                if pair.first in self.obstacle_geoms or pair.second in self.obstacle_geoms:
                    self.geom_data.collisionRequests[k].security_margin = self.margin

    def _add_obstacle(self, name, geometry, placement, min_joint=1):
        index = self.geom.addGeometryObject(_geometry_object(name, 0, geometry, placement))
        self.obstacle_geoms.add(index)
        for i in self.robot_geoms:
            if self.geom.geometryObjects[i].parentJoint >= min_joint:
                self.geom.addCollisionPair(pin.CollisionPair(i, index))
        self._rebuild()
        return index

    def add_box(self, name, size, position, rotation=None):
        """Box obstacle. size = [x, y, z] full lengths (m), position = centre (m)."""
        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        placement = pin.SE3(rotation, np.asarray(position, dtype=float))
        return self._add_obstacle(name, fcl.Box(*[float(s) for s in size]), placement)

    def add_sphere(self, name, radius, position):
        placement = pin.SE3(np.eye(3), np.asarray(position, dtype=float))
        return self._add_obstacle(name, fcl.Sphere(float(radius)), placement)

    def add_cylinder(self, name, radius, height, position, rotation=None):
        """Cylinder obstacle with its axis along its own z."""
        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
        placement = pin.SE3(rotation, np.asarray(position, dtype=float))
        return self._add_obstacle(name, fcl.Cylinder(float(radius), float(height)), placement)

    def disable_pair(self, name_a, name_b, rebuild=True):
        """Stop checking one pair of geometries (names as printed by colliding_pairs)."""
        a = self.geom.getGeometryId(name_a)
        b = self.geom.getGeometryId(name_b)
        self.geom.removeCollisionPair(pin.CollisionPair(min(a, b), max(a, b)))
        self.ignored_pairs.append((name_a, name_b))
        if rebuild:
            self._rebuild()

    # -- queries -----------------------------------------------------------------------

    def is_free(self, angles, exact=False):
        """True if the joint angles are within limits and nothing collides.

        exact=False keeps the planning margin from the floor and obstacles.
        exact=True tests the true shapes only.
        """
        if not self.space.within_limits(angles):
            return False
        q = self.space.q(angles)
        geom_data = self.geom_data_exact if exact else self.geom_data
        return not pin.computeCollisions(self.model, self.data, self.geom, geom_data, q, True)

    def colliding_pairs(self, angles):
        """Names of every geometry pair in collision at these joint angles."""
        q = self.space.q(angles)
        pin.computeCollisions(self.model, self.data, self.geom, self.geom_data, q, False)
        pairs = []
        for k, pair in enumerate(self.geom.collisionPairs):
            if self.geom_data.collisionResults[k].isCollision():
                pairs.append((self.geom.geometryObjects[pair.first].name,
                              self.geom.geometryObjects[pair.second].name))
        return pairs

    def edge_free(self, a, b, resolution, wrap=True):
        """True if the straight joint-space move from a to b is collision-free.

        wrap=True takes the short way round on continuous joints. wrap=False moves along
        the plain difference b - a, for paths that are already unwrapped.
        """
        a = np.asarray(a, dtype=float)
        d = self.space.diff(a, b) if wrap else np.asarray(b, dtype=float) - a
        steps = max(1, int(np.ceil(np.linalg.norm(d) / resolution)))
        # Check the far end first, then the middle points: failures are found sooner.
        for k in [steps] + list(range(1, steps)):
            if not self.is_free(a + d * (k / steps)):
                return False
        return True


# --------------------------------------------------------------------------------------
# Inverse kinematics
# --------------------------------------------------------------------------------------

def solve_ik(model, frame, target, start_angles, world=None, restarts=20, iterations=300,
             tolerance=1e-4, damping=1e-2, seed=0):
    """Joint angles that put `frame` at `target` (a pin.SE3), or None if none was found.

    The first attempt starts from start_angles, so the answer is usually the nearby one.
    Later attempts start from random angles. Answers outside joint limits or (when world
    is given) in collision are rejected.
    """
    space = JointSpace(model)
    data = model.createData()
    rng = np.random.default_rng(seed)

    for attempt in range(restarts):
        angles = np.array(start_angles, dtype=float) if attempt == 0 else space.sample(rng)
        for _ in range(iterations):
            q = space.q(angles)
            pin.framesForwardKinematics(model, data, q)
            error = pin.log6(data.oMf[frame].actInv(target)).vector
            if np.linalg.norm(error) < tolerance:
                break
            jacobian = pin.computeFrameJacobian(model, data, q, frame, pin.ReferenceFrame.LOCAL)
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
            angles = angles + np.clip(step, -0.2, 0.2)
            # Keep limited joints inside their range.
            limited = ~space.continuous
            angles[limited] = np.clip(angles[limited], space.lower[limited], space.upper[limited])
        else:
            continue

        angles = space.wrap(angles)
        if not space.within_limits(angles):
            continue
        if world is not None and not world.is_free(angles):
            continue
        return angles
    return None


# --------------------------------------------------------------------------------------
# RRT*
# --------------------------------------------------------------------------------------

class RRTStar:
    """RRT* in joint space. Path cost is joint-space length (radians)."""

    def __init__(self, world, step=0.35, goal_bias=0.10, max_iterations=20000, time_limit=20.0,
                 refine_iterations=1000, resolution=0.02, radius=0.9, max_neighbors=12,
                 goal_radius=1.0, goal_spread=0.15, seed=0):
        self.world = world
        self.space = world.space
        self.step = step
        self.goal_bias = goal_bias
        self.max_iterations = max_iterations
        self.time_limit = time_limit
        self.refine_iterations = refine_iterations   # extra iterations after the first solution
        self.resolution = resolution                 # spacing (rad) of collision checks on an edge
        self.radius = radius                         # neighbourhood (rad) for choosing parents / rewiring
        self.max_neighbors = max_neighbors
        self.goal_radius = goal_radius               # try a direct link to the goal within this (rad)
        self.goal_spread = goal_spread               # share of samples drawn near the goal
        self.rng = np.random.default_rng(seed)
        self.stats = {}

    def plan(self, start, goal):
        """List of joint-angle waypoints from start to goal, or None.

        The waypoints are unwrapped: each one is reached from the one before by the plain
        difference, so continuous joints can run past +-pi instead of jumping.
        """
        space, world = self.space, self.world
        start = space.wrap(start)
        goal = space.wrap(goal)
        t0 = time.perf_counter()
        self.stats = {"iterations": 0, "nodes": 1, "time_s": 0.0, "cost": None, "direct": False}

        if not world.is_free(start):
            raise ValueError(f"Start configuration is not allowed: {self._why(start)}")
        if not world.is_free(goal):
            raise ValueError(f"Goal configuration is not allowed: {self._why(goal)}")

        # A straight move in joint space is the shortest possible path, so try it first.
        if world.edge_free(start, goal, self.resolution):
            self.stats.update(direct=True, cost=float(space.distance(start, goal)),
                              time_s=time.perf_counter() - t0)
            return unwrap_path(space, [start, goal])

        nodes = np.zeros((self.max_iterations + 1, space.n))
        nodes[0] = start
        parent = [-1]
        cost = [0.0]
        children = [[]]
        count = 1
        goal_links = {}            # node index -> distance from that node to the goal
        first_solution_at = None

        for iteration in range(1, self.max_iterations + 1):
            self.stats["iterations"] = iteration
            if time.perf_counter() - t0 > self.time_limit:
                break
            if first_solution_at is not None and iteration - first_solution_at > self.refine_iterations:
                break

            draw = self.rng.random()
            if draw < self.goal_bias:
                sample = goal
            elif draw < self.goal_bias + self.goal_spread:
                sample = space.wrap(goal + self.rng.normal(0.0, 0.5, space.n))
            else:
                sample = space.sample(self.rng)
            distances = space.distance(nodes[:count], sample)
            nearest = int(np.argmin(distances))
            direction = space.diff(nodes[nearest], sample)
            length = np.linalg.norm(direction)
            if length < 1e-9:
                continue
            new = space.wrap(nodes[nearest] + direction * min(1.0, self.step / length))
            if not world.edge_free(nodes[nearest], new, self.resolution):
                continue

            # Choose the cheapest collision-free parent among the neighbours.
            to_new = space.distance(nodes[:count], new)
            near = np.flatnonzero(to_new <= self.radius)
            near = near[np.argsort(to_new[near])][:self.max_neighbors]
            best_parent = nearest
            best_cost = cost[nearest] + to_new[nearest]
            for i in sorted(near, key=lambda i: cost[i] + to_new[i]):
                candidate = cost[i] + to_new[i]
                if candidate >= best_cost - 1e-12:
                    break
                if world.edge_free(nodes[i], new, self.resolution):
                    best_parent, best_cost = int(i), candidate
                    break

            index = count
            nodes[index] = new
            parent.append(best_parent)
            cost.append(best_cost)
            children.append([])
            children[best_parent].append(index)
            count += 1

            # Rewire: route neighbours through the new node where that is shorter.
            for i in near:
                i = int(i)
                through_new = best_cost + to_new[i]
                if through_new < cost[i] - 1e-9 and world.edge_free(new, nodes[i], self.resolution):
                    children[parent[i]].remove(i)
                    parent[i] = index
                    children[index].append(i)
                    saving = cost[i] - through_new
                    stack = [i]
                    while stack:
                        node = stack.pop()
                        cost[node] -= saving
                        stack.extend(children[node])

            # Connect to the goal when close enough.
            to_goal = float(space.distance(new, goal))
            if to_goal <= self.goal_radius and world.edge_free(new, goal, self.resolution):
                goal_links[index] = to_goal
                if first_solution_at is None:
                    first_solution_at = iteration

        self.stats["nodes"] = count
        self.stats["time_s"] = time.perf_counter() - t0
        if not goal_links:
            return None

        last = min(goal_links, key=lambda i: cost[i] + goal_links[i])
        self.stats["cost"] = float(cost[last] + goal_links[last])
        path = [goal]
        while last != -1:
            path.append(nodes[last].copy())
            last = parent[last]
        return unwrap_path(space, path[::-1])

    def _why(self, angles):
        if not self.space.within_limits(angles):
            return "outside joint limits"
        pairs = self.world.colliding_pairs(angles)
        return "collision between " + ", ".join(f"{a} and {b}" for a, b in pairs[:4])

    def shortcut(self, path, attempts=500, spacing=0.1):
        """Shorten an unwrapped path by replacing stretches with straight moves where free.

        Works on points spread along the path, so it can cut across corners between waypoints.
        """
        space, world = self.space, self.world
        points = list(_dense_path(path, spacing))
        for _ in range(attempts):
            if len(points) < 3:
                break
            i, j = sorted(self.rng.choice(len(points), size=2, replace=False))
            if j - i < 2:
                continue
            # Try the short way round on continuous joints first, then the path's own direction.
            short_end = points[i] + space.diff(points[i], points[j])
            for end in (short_end, points[j]):
                if world.edge_free(points[i], end, self.resolution, wrap=False):
                    shift = end - points[j]          # whole turns on continuous joints, or zero
                    bridge = list(_dense_path([points[i], end], spacing))
                    points = points[:i] + bridge + [p + shift for p in points[j + 1:]]
                    break

        # Drop points that lie on a straight line between their neighbours.
        kept = [points[0]]
        for k in range(1, len(points) - 1):
            a = points[k] - kept[-1]
            b = points[k + 1] - points[k]
            cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            if cosine < 1.0 - 1e-6:
                kept.append(points[k])
        kept.append(points[-1])
        return kept

    def path_length(self, path):
        """Joint-space length (rad) of an unwrapped path."""
        return float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))


# --------------------------------------------------------------------------------------
# Path -> timed trajectory
# --------------------------------------------------------------------------------------

def unwrap_path(space, path):
    """Rewrite a path so each waypoint is reached by the plain difference from the last one.

    Continuous joints take the short way round between consecutive waypoints, and their
    angles then run on past +-pi instead of jumping.
    """
    points = [np.asarray(path[0], dtype=float)]
    for target in path[1:]:
        points.append(points[-1] + space.diff(points[-1], target))
    return points


def _dense_path(path, spacing):
    """Points along an unwrapped path at roughly `spacing` radians apart."""
    points = [np.asarray(path[0], dtype=float)]
    for target in path[1:]:
        d = np.asarray(target, dtype=float) - points[-1]
        steps = max(1, int(np.ceil(np.linalg.norm(d) / spacing)))
        base = points[-1]
        for k in range(1, steps + 1):
            points.append(base + d * (k / steps))
    return np.array(points)


def _time_filter(values, window):
    """Moving average over `window` samples along time, applied twice (smooth acceleration)."""
    if window < 2:
        return values
    half = max(1, window // 2)
    kernel = np.ones(half) / half
    out = values
    for _ in range(2):
        padded = np.pad(out, ((half, half), (0, 0)), mode="edge")
        out = np.column_stack([np.convolve(padded[:, j], kernel, mode="same")
                               for j in range(values.shape[1])])[half:-half]
    return out


def _round_corners(points, sigma):
    """Gaussian smoothing of a dense path (sigma in samples). The two ends stay fixed."""
    if sigma < 0.5:
        return points
    half = int(np.ceil(3 * sigma))
    x = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    # Mirror the path through each end point, which keeps the ends exactly in place.
    n = len(points)
    index = np.arange(-half, n + half)
    reflected = np.where(index < 0, -index, np.where(index >= n, 2 * (n - 1) - index, index))
    reflected = np.clip(reflected, 0, n - 1)
    padded = points[reflected].copy()
    padded[:half] = 2 * points[0] - padded[:half]
    padded[-half:] = 2 * points[-1] - padded[-half:]
    return np.column_stack([np.convolve(padded[:, j], kernel, mode="valid")
                            for j in range(points.shape[1])])


def build_trajectory(model, path, frame, dt, world=None, max_joint_speed=0.25,
                     max_joint_accel=0.8, corner_radius=0.12, spacing=0.004, filter_time=0.08):
    """Smooth, timed trajectory along an unwrapped joint-space path (see unwrap_path).

    Corners of the path are rounded (by about corner_radius radians), then the speed along
    the path is chosen so that no joint exceeds max_joint_speed (rad/s) or max_joint_accel
    (rad/s^2): the arm slows down for bends, and starts and ends at rest.

    Returns a dict:
      time       (N,)        seconds
      angles     (N, 7)      joint angles (rad, unwrapped, indexed like sim.v)
      velocity   (N, 7)      joint velocities (rad/s)
      tool_pose  (N, 4, 4)   pose of `frame` in the base frame
      tool_vel   (N, 6)      [linear; angular] velocity of `frame`, base-aligned axes
      duration   float       seconds
    """
    space = JointSpace(model)
    dense = _dense_path(path, spacing)
    if np.linalg.norm(dense[-1] - dense[0]) < 1e-9 and len(dense) <= 2:
        raise ValueError("Start and goal are the same configuration.")

    # Round the corners, backing off if the rounded path loses its clearance.
    points = dense
    if len(path) > 2:
        sigma = corner_radius / spacing
        while sigma >= 0.5:
            candidate = _round_corners(dense, sigma)
            stride = max(1, len(candidate) // 800)
            if world is None or all(world.is_free(p) for p in candidate[::stride]):
                points = candidate
                break
            sigma /= 2

    # Resample at even steps of path length.
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    length = arc[-1]
    if length < 1e-9:
        raise ValueError("Start and goal are the same configuration.")
    n = max(3, int(np.ceil(length / spacing)) + 1)
    s_grid = np.linspace(0.0, length, n)
    q_grid = np.column_stack([np.interp(s_grid, arc, points[:, j]) for j in range(points.shape[1])])
    ds = s_grid[1] - s_grid[0]

    # Speed limit along the path from the joint speed limit and from bends.
    d1 = np.gradient(q_grid, ds, axis=0)             # joint change per unit path length
    d2 = np.gradient(d1, ds, axis=0)                 # bending
    slope = np.maximum(np.abs(d1).max(axis=1), 1e-9)
    bend = np.maximum(np.abs(d2).max(axis=1), 1e-9)
    speed = np.minimum(max_joint_speed / slope, np.sqrt(0.5 * max_joint_accel / bend))
    accel_along = 0.5 * max_joint_accel / slope.max()

    # Start and end at rest; never speed up or slow down faster than accel_along.
    speed[0] = speed[-1] = 0.0
    for i in range(n - 1):
        speed[i + 1] = min(speed[i + 1], np.sqrt(speed[i] ** 2 + 2 * accel_along * ds))
    for i in range(n - 1, 0, -1):
        speed[i - 1] = min(speed[i - 1], np.sqrt(speed[i] ** 2 + 2 * accel_along * ds))
    t_grid = np.concatenate([[0.0], np.cumsum(2 * ds / (speed[:-1] + speed[1:]))])

    window = int(round(filter_time / dt))
    hold = window + 1                                # samples at rest before and after the move
    stretch = 1.0
    for _ in range(6):
        total = t_grid[-1] * stretch
        t_move = np.arange(int(np.ceil(total / dt)) + 1) * dt
        s = np.interp(t_move, t_grid * stretch, s_grid)
        s = np.concatenate([np.zeros(hold), s, np.full(hold, length)])
        angles = np.column_stack([np.interp(s, s_grid, q_grid[:, j]) for j in range(q_grid.shape[1])])
        angles = _time_filter(angles, window)
        velocity = np.gradient(angles, dt, axis=0)
        velocity[0] = 0.0
        velocity[-1] = 0.0
        accel = np.gradient(velocity, dt, axis=0)
        over = max(np.abs(velocity).max() / max_joint_speed,
                   np.sqrt(np.abs(accel).max() / max_joint_accel))
        if over <= 1.0:
            break
        stretch *= over * 1.02
    t = np.arange(len(angles)) * dt
    duration = t[-1]

    # Tool pose and tool velocity at every step.
    data = model.createData()
    tool_pose = np.zeros((len(t), 4, 4))
    tool_vel = np.zeros((len(t), 6))
    for k in range(len(t)):
        q = space.q(angles[k])
        jacobian = pin.computeFrameJacobian(model, data, q, frame,
                                            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        pin.updateFramePlacement(model, data, frame)
        tool_pose[k] = data.oMf[frame].homogeneous
        tool_vel[k] = jacobian @ velocity[k]

    return {"time": t, "angles": angles, "velocity": velocity, "tool_pose": tool_pose,
            "tool_vel": tool_vel, "duration": float(duration)}


# --------------------------------------------------------------------------------------
# One call that does everything
# --------------------------------------------------------------------------------------

def plan_to_pose(model, world, start_angles, goal_position, goal_rotation, frame, dt,
                 max_joint_speed=0.25, max_joint_accel=0.8, seed=0, attempts=3, verbose=True,
                 **rrt_options):
    """Plan from the current joint angles to a tool pose and return a timed trajectory.

    start_angles:  7 joint angles in radians (indexed like sim.v).
    goal_position: [x, y, z] of `frame` in the base frame (m).
    goal_rotation: 3x3 rotation of `frame` in the base frame.
    frame:         model frame id the goal refers to (for example sim.tip_frame).

    Raises RuntimeError if no goal configuration or no path is found.
    """
    space = world.space
    start = space.wrap(start_angles)
    target = pin.SE3(np.asarray(goal_rotation, dtype=float), np.asarray(goal_position, dtype=float))

    goal = solve_ik(model, frame, target, start, world=world, seed=seed)
    if goal is None:
        raise RuntimeError("No collision-free joint configuration reaches the goal pose.")

    # RRT* results vary with the random seed, so retry with a new seed if an attempt fails.
    trajectory = None
    problem = "no path found"
    for attempt in range(attempts):
        planner = RRTStar(world, seed=seed + attempt, **rrt_options)
        path = planner.plan(start, goal)
        if path is None:
            problem = (f"no path found ({planner.stats['iterations']} iterations, "
                       f"{planner.stats['time_s']:.1f} s)")
        else:
            raw_points = len(path)
            raw_length = planner.path_length(path)
            path = planner.shortcut(path)
            candidate = build_trajectory(model, path, frame, dt, world=world,
                                         max_joint_speed=max_joint_speed,
                                         max_joint_accel=max_joint_accel)
            # Final check of exactly what will be executed, against the true shapes.
            stride = max(1, len(candidate["angles"]) // 1000)
            if all(world.is_free(a, exact=True) for a in candidate["angles"][::stride]):
                trajectory = candidate
                break
            problem = "the timed trajectory was not collision-free"
        if verbose:
            print(f"Plan attempt {attempt + 1} of {attempts} failed: {problem}.")
    if trajectory is None:
        raise RuntimeError(f"RRT* planning failed after {attempts} attempts: {problem}.")

    trajectory["path"] = path
    trajectory["goal_angles"] = goal
    trajectory["stats"] = dict(planner.stats, waypoints_raw=raw_points, waypoints=len(path),
                               length_raw=raw_length, length=planner.path_length(path))
    if verbose:
        stats = trajectory["stats"]
        how = "straight joint-space move" if stats["direct"] else \
              f"RRT* with {stats['nodes']} nodes in {stats['iterations']} iterations"
        print(f"Plan: {how}, {stats['time_s']:.2f} s to plan, {stats['waypoints']} waypoints, "
              f"path length {stats['length']:.2f} rad, duration {trajectory['duration']:.1f} s.")
    return trajectory