from dataclasses import dataclass, field
from numbers import Integral

import coal
import numpy as np
import pinocchio as pin
import meshcat.geometry as geometry


@dataclass(frozen=True)
class Obstacle:
    name: str
    kind: str
    position: tuple
    rpy: tuple
    size: tuple
    color: tuple
    friction: tuple
    visual_id: str
    collision_id: str
    collision_geometry: object = field(repr=False, compare=False)
    placement: object = field(repr=False, compare=False)  # world-from-shape SE3


@dataclass(frozen=True)
class ObstacleDistance:
    obstacle_name: str
    robot_body: str
    robot_geometry_id: int             # index in robot collision_model
    obstacle_geometry_id: str          # unique name within its ObstacleScene
    distance: float                    # metres; signed closest-feature distance
    robot_point_W: np.ndarray
    obstacle_point_W: np.ndarray
    normal_W: np.ndarray               # points from obstacle toward robot
    normal_valid: bool                 # false for an undefined/degenerate normal

    @property
    def is_collision(self):
        return self.distance <= 0.0     # includes touching


def _finite_vector(value, size, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain {size} finite values")
    return value


def _dimensions(kind, size):
    """Shape specification/validation, independent of geometry libraries."""
    if kind not in ("sphere", "cube", "box", "cylinder"):
        raise ValueError("kind must be 'sphere', 'cube', 'box', or 'cylinder'")
    if size is None:
        size = {"sphere": .05, "cube": .1, "box": (.1,.1,.1),
                "cylinder": (.05,.2)}[kind]
    dimensions = np.asarray(size, dtype=float)
    if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
        raise ValueError("All shape dimensions must be finite and positive")
    if kind == "sphere":
        if dimensions.size != 1:
            raise ValueError("Sphere size is one radius")
        radius = float(dimensions.reshape(-1)[0])
        return (radius,), 2 * radius
    if kind in ("cube", "box"):
        if dimensions.ndim == 0:
            dimensions = np.repeat(dimensions, 3)
        if dimensions.shape != (3,):
            raise ValueError("Cube/box size is one side length or [x,y,z] lengths")
        return tuple(float(x) for x in dimensions), float(np.max(dimensions))
    if dimensions.shape != (2,):
        raise ValueError("Cylinder size is [radius,height]; its local axis is z")
    radius, height = (float(x) for x in dimensions)
    return (radius, height), max(2 * radius, height)


def _placements(position, quantity, spacing, rpy, extent):
    """Expand one center plus spacing, or validate explicit centers and RPY."""
    positions = np.asarray(position, dtype=float)
    if positions.shape != (3,) and not (positions.ndim == 2 and positions.shape[1] == 3):
        raise ValueError("position must be [x,y,z] or a (quantity,3) array")
    if not np.all(np.isfinite(positions)):
        raise ValueError("position must be finite")
    if quantity is None:
        quantity = 1 if positions.ndim == 1 else len(positions)
    if isinstance(quantity, bool) or not isinstance(quantity, Integral) or quantity < 1:
        raise ValueError("quantity must be a positive integer")
    if positions.ndim == 1:
        step = (np.array([extent+.1,0.,0.]) if spacing is None
                else _finite_vector(spacing, 3, "spacing"))
        positions = positions + np.arange(quantity)[:, None] * step
    elif len(positions) != quantity:
        raise ValueError("Number of centers must match quantity")
    elif spacing is not None:
        raise ValueError("Use explicit centers or spacing, not both")
    rotations = np.asarray(rpy, dtype=float)
    if rotations.shape == (3,):
        rotations = np.tile(rotations, (quantity, 1))
    if rotations.shape != (quantity, 3) or not np.all(np.isfinite(rotations)):
        raise ValueError("rpy must be one triple or one triple per obstacle")
    return positions, rotations

def _appearance(color, friction):
    """Validate display color and retained friction metadata."""
    rgba = _finite_vector(color, 4, "color")
    if np.any(rgba < 0) or np.any(rgba > 1) or rgba[3] == 0:
        raise ValueError("RGBA must be in [0,1], with positive alpha")
    mu = _finite_vector(friction, 2, "friction")
    if not mu[0] >= mu[1] >= 0:
        raise ValueError("Friction must satisfy static >= dynamic >= 0")
    return tuple(rgba), tuple(mu)

def _coal_shape(kind, size):
    constructors = {"sphere": coal.Sphere, "cube": coal.Box,
                    "box": coal.Box, "cylinder": coal.Cylinder}
    return constructors[kind](*size)

def _draw_obstacle(viewer, obstacle):
    size = obstacle.size
    transform = obstacle.placement.homogeneous.copy()
    if obstacle.kind == "sphere":
        shape = geometry.Sphere(size[0])
    elif obstacle.kind in ("cube", "box"):
        shape = geometry.Box(size)
    else:
        shape = geometry.Cylinder(height=size[1], radius=size[0])
        # Meshcat cylinders run along local y; Coal/Drake cylinders use z.
        correction = np.eye(4)
        correction[:3, :3] = np.array([[1.,0.,0.], [0.,0.,-1.], [0.,1.,0.]])
        transform = transform @ correction
    rgb = np.rint(np.asarray(obstacle.color[:3]) * 255).astype(int)
    color = (int(rgb[0]) << 16) | (int(rgb[1]) << 8) | int(rgb[2])
    material = geometry.MeshLambertMaterial(
        color=color,
        opacity=float(obstacle.color[3]),
        transparent=bool(obstacle.color[3] < 1.0),
    )
    viewer[obstacle.visual_id].set_object(shape, material)
    viewer[obstacle.visual_id].set_transform(transform)

class ObstacleScene:
    def __init__(self, viewer=None, root="obstacles"):
        if not isinstance(root, str) or not root.strip() or not root.strip('/'):
            raise ValueError("root must be a nonempty Meshcat path")
        self.viewer = viewer
        self.root = root.rstrip('/')
        self.obstacles = []

    def display(self, viewer=None):
        """Display/reload all obstacles; can attach a viewer after creation."""
        if viewer is not None:
            self.viewer = viewer
        if self.viewer is None:
            raise ValueError("Provide a Meshcat viewer to display obstacles")
        for obstacle in self.obstacles:
            _draw_obstacle(self.viewer, obstacle)

    def clear(self):
        # Delete only geometry registered by this scene, not the robot/camera.
        if self.viewer is not None:
            for obstacle in self.obstacles:
                self.viewer[obstacle.visual_id].delete()
        self.obstacles.clear()

def get_obs(scene, position, kind="sphere", quantity=None, *, size=None,
            spacing=None, rpy=(0.0,0.0,0.0), color=(0.9,0.25,0.1,1.0),
            name=None, friction=(0.8,0.6)):

    if not isinstance(scene, ObstacleScene):
        raise TypeError("scene must be an ObstacleScene")
    if not isinstance(kind, str):
        raise ValueError("kind must be a shape name")
    kind = kind.lower()
    dimensions, extent = _dimensions(kind, size)
    positions, rotations = _placements(position, quantity, spacing, rpy, extent)
    rgba, mu = _appearance(color, friction)
    if name is None:
        name = f"{kind}_obstacle_{len(scene.obstacles)}"
    if not isinstance(name, str) or not name.strip() or '/' in name or '\\' in name:
        raise ValueError("name must be a nonempty prefix without path separators")
    labels = [f"{name}_{i+1}" for i in range(len(positions))]
    if set(labels).intersection(o.name for o in scene.obstacles):
        raise ValueError(f"Obstacle name already exists: {name}")

    # Validate/build the complete batch before adding it to the registry.
    records = []
    for label, center, angles in zip(labels, positions, rotations):
        pose = pin.SE3(pin.rpy.rpyToMatrix(angles), center)
        records.append(Obstacle(
            name=label, kind=kind, position=tuple(center), rpy=tuple(angles),
            size=dimensions, color=rgba, friction=mu,
            visual_id=f"{scene.root}/{label}", collision_id=label,
            collision_geometry=_coal_shape(kind, dimensions), placement=pose))
    if scene.viewer is not None:
        for obstacle in records:
            _draw_obstacle(scene.viewer, obstacle)
    scene.obstacles.extend(records)
    return records

def _distance_record(model, geometry, index, pose, obstacle, request, max_distance):
    """Coal adapter: query one pair and convert the result to our record."""
    body = (model.frames[geometry.parentFrame].name
            if geometry.parentFrame < model.nframes else model.names[geometry.parentJoint])
    result = coal.DistanceResult()
    try:
        distance = float(coal.distance(
            geometry.geometry, coal.Transform3s(pose.rotation, pose.translation),
            obstacle.collision_geometry,
            coal.Transform3s(obstacle.placement.rotation, obstacle.placement.translation),
            request, result))
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError(f"Distance query failed for {geometry.name} and {obstacle.name}: {exc}") from exc
    if not np.isfinite(distance):
        raise RuntimeError(f"Nonfinite distance for {geometry.name} and {obstacle.name}")
    if distance > max_distance:
        return None
    robot_point = np.asarray(result.getNearestPoint1()).copy()
    obstacle_point = np.asarray(result.getNearestPoint2()).copy()
    if not np.all(np.isfinite(robot_point)) or not np.all(np.isfinite(obstacle_point)):
        raise RuntimeError(f"Nonfinite witness points for {geometry.name} and {obstacle.name}")
    # Coal's normal points from shape 1 (robot) toward shape 2.
    normal = -np.asarray(result.normal).copy()
    norm = np.linalg.norm(normal)
    valid = bool(np.isfinite(norm) and norm > 1e-12)
    normal = normal / norm if valid else np.full(3, np.nan)
    return ObstacleDistance(
        obstacle_name=obstacle.name, robot_body=body, robot_geometry_id=index,
        obstacle_geometry_id=obstacle.collision_id, distance=distance,
        robot_point_W=robot_point, obstacle_point_W=obstacle_point,
        normal_W=normal, normal_valid=valid)


def query_obstacle_distances(model, data, collision_model, q, obstacles, *,
                             geometry_data=None, max_distance=np.inf):

    q = _finite_vector(q, model.nq, "q")
    if not pin.isNormalized(model, q):
        raise ValueError("q must be a valid normalized Pinocchio configuration")
    if not np.isscalar(max_distance) or np.isnan(max_distance) or max_distance < 0:
        raise ValueError("max_distance must be nonnegative (or infinity)")
    obstacles = list(obstacles)
    if not all(isinstance(o, Obstacle) for o in obstacles):
        raise TypeError("obstacles must contain Obstacle records")
    if geometry_data is None:
        geometry_data = collision_model.createData()
    if len(geometry_data.oMg) != collision_model.ngeoms:
        raise ValueError("GeometryData does not match collision_model; recreate it")
    pin.updateGeometryPlacements(model, data, collision_model, geometry_data, q)
    request = coal.DistanceRequest()
    request.enable_signed_distance = True
    results = []
    for obstacle in obstacles:
        for index, geometry in enumerate(collision_model.geometryObjects):
            result = _distance_record(model, geometry, index, geometry_data.oMg[index],
                                      obstacle, request, max_distance)
            if result is not None:
                results.append(result)
    return results


def query_obstacle_collisions(model, data, collision_model, q, obstacles, *, geometry_data=None):
    """Return distance records at contact/penetration, including touching."""
    return query_obstacle_distances(model, data, collision_model, q, obstacles,
                                    geometry_data=geometry_data, max_distance=0.)
# from get_obs import ObstacleScene, get_obs



def main():
    # 1. Create a container for the obstacles.
    scene = ObstacleScene()

    # 2. Create one obstacle.
    obstacles = get_obs(
        scene,
        position=[0.6, 0.0, 0.5],  # Center [x, y, z], in metres
        kind="sphere",
        size=0.1,                  # Radius, in metres
        name="test_sphere",
    )

    # 3. Inspect what was created.
    sphere = obstacles[0]
    print(sphere)
    print("Collision shape:", sphere.collision_geometry)
    print("World pose:\n", sphere.placement.homogeneous)


if __name__ == "__main__":
    main()