"""Run: python -m unittest discover -s tests -v. No Meshcat server needed."""
from pathlib import Path
import unittest

import coal
import numpy as np
import pinocchio as pin

from get_obs import (ObstacleScene, get_obs, query_obstacle_distances,
                     query_obstacle_collisions)
import get_obs as module


class FakeViewer:
    def __init__(self):
        self.nodes = {}
    def __getitem__(self, key):
        return self.nodes.setdefault(key, FakeNode())


class FakeNode:
    def set_object(self, geometry, material):
        self.geometry, self.material = geometry, material
    def set_transform(self, transform):
        self.transform = transform.copy()
    def delete(self):
        self.deleted = True


class ObstacleTests(unittest.TestCase):
    def robot(self):
        model = pin.Model()
        joint = model.addJoint(0, pin.JointModelPX(), pin.SE3.Identity(), 'slide')
        frame = model.addFrame(pin.Frame('robot_link', joint, 0, pin.SE3.Identity(), pin.FrameType.BODY))
        geometry = pin.GeometryModel()
        geometry.addGeometryObject(pin.GeometryObject('robot_sphere', joint, frame,
                                                      pin.SE3.Identity(), coal.Sphere(.1)))
        return model, model.createData(), geometry

    def test_shapes_and_defaults(self):
        scene = ObstacleScene()
        kinds = ('sphere','cube','box','cylinder')
        for kind in kinds:
            result = get_obs(scene, [0,0,0], kind)[0]
            self.assertEqual(result.kind,kind)
            self.assertEqual(result.friction,(.8,.6))
        self.assertEqual(len(scene.obstacles),4)
        self.assertEqual(scene.obstacles[0].size,(.05,))
        self.assertEqual(scene.obstacles[1].size,(.1,.1,.1))

    def test_quantity_spacing_and_per_object_rotation(self):
        scene=ObstacleScene()
        objects=get_obs(scene,[1,2,3], 'box', 3, size=[.1,.2,.3])
        np.testing.assert_allclose([o.position for o in objects],[[1,2,3],[1.4,2,3],[1.8,2,3]])
        objects=get_obs(scene,[[0,0,0],[1,1,1]],'cylinder',size=[.1,.4],rpy=[[0,0,0],[0,np.pi/2,0]])
        np.testing.assert_allclose(objects[1].placement.rotation @ [0,0,1], [1,0,0],atol=1e-12)

    def test_invalid_batch_does_not_modify_scene(self):
        scene=ObstacleScene()
        cases=(dict(size=-1),dict(quantity=0),dict(quantity=True),dict(color=[1,0,0,0]),
               dict(friction=[.1,.2]),dict(rpy=[0,np.nan,0]),dict(position=[[0,0,0]],spacing=[1,0,0]))
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                args=dict(position=[0,0,0]);args.update(kwargs)
                with self.assertRaises(ValueError):get_obs(scene,**args)
                self.assertEqual(len(scene.obstacles),0)
        get_obs(scene,[0,0,0],name='one')
        with self.assertRaises(ValueError):get_obs(scene,[1,0,0],name='one')
        self.assertEqual(len(scene.obstacles),1)

    def test_signed_distances_witness_points_and_normal_direction(self):
        model,data,geometry=self.robot()
        for center, expected in ((1.,.7),(.3,0.),(.15,-.15)):
            with self.subTest(center=center):
                scene=ObstacleScene()
                objects=get_obs(scene,[center,0,0],size=.2)
                result=query_obstacle_distances(model,data,geometry,np.zeros(1),objects)[0]
                self.assertAlmostEqual(result.distance,expected,places=7)
                self.assertEqual(result.robot_body,'robot_link')
                self.assertTrue(result.normal_valid)
                np.testing.assert_allclose(result.normal_W,[-1,0,0],atol=1e-8)
                np.testing.assert_allclose(result.robot_point_W-result.obstacle_point_W,
                                           result.distance*result.normal_W,atol=1e-8)
        objects=get_obs(ObstacleScene(),[.15,0,0],size=.2)
        self.assertEqual(len(query_obstacle_collisions(model,data,geometry,np.zeros(1),objects)),1)

    def test_current_q_is_used_and_geometry_data_reusable(self):
        model,data,geometry=self.robot();gd=geometry.createData()
        obstacles=get_obs(ObstacleScene(),[1,0,0],size=.2)
        first=query_obstacle_distances(model,data,geometry,np.array([0.]),obstacles,geometry_data=gd)[0]
        second=query_obstacle_distances(model,data,geometry,np.array([.5]),obstacles,geometry_data=gd)[0]
        self.assertAlmostEqual(first.distance,.7)
        self.assertAlmostEqual(second.distance,.2)
        self.assertEqual(query_obstacle_distances(model,data,geometry,np.zeros(1),obstacles,max_distance=.1),[])
        with self.assertRaises(ValueError):query_obstacle_distances(model,data,geometry,np.zeros(1),obstacles,max_distance=-1)

    def test_rotated_box_and_z_axis_cylinder(self):
        model,data,geometry=self.robot()
        objects=get_obs(ObstacleScene(),[1,0,0],'box',size=[.4,.2,.2],rpy=[0,0,np.pi/2])
        self.assertAlmostEqual(query_obstacle_distances(model,data,geometry,np.zeros(1),objects)[0].distance,.8,places=6)
        objects=get_obs(ObstacleScene(),[0,0,.8],'cylinder',size=[.2,1.])
        self.assertAlmostEqual(query_obstacle_distances(model,data,geometry,np.zeros(1),objects)[0].distance,.2,places=6)

    def test_meshcat_cylinder_axis_matches_coal(self):
        viewer=FakeViewer();scene=ObstacleScene(viewer)
        obstacle=get_obs(scene,[1,2,3],'cylinder',size=[.1,.4],rpy=[.2,.3,.4])[0]
        node=viewer.nodes[obstacle.visual_id]
        np.testing.assert_allclose(node.transform[:3,3],[1,2,3])
        np.testing.assert_allclose(node.transform[:3,:3] @ [0,1,0],obstacle.placement.rotation @ [0,0,1])
        self.assertEqual(node.geometry.height,.4)
        scene.clear()
        self.assertTrue(node.deleted)
        self.assertEqual(scene.obstacles,[])

    def test_display_can_be_attached_after_geometry_creation(self):
        scene=ObstacleScene()
        objects=[]
        for kind in ('sphere','cube','box','cylinder'):
            objects += get_obs(scene,[1,2,3],kind,color=[.5,.2,.1,.7])
        viewer=FakeViewer()
        scene.display(viewer)
        self.assertEqual(len(viewer.nodes),4)
        for obstacle in objects:
            np.testing.assert_allclose(viewer.nodes[obstacle.visual_id].transform[:3,3],[1,2,3])
            self.assertEqual(viewer.nodes[obstacle.visual_id].material.opacity,.7)

    def test_real_gen3_meshes_without_changing_robot_geometry(self):
        urdf=Path(module.__file__).resolve().parent/'robot/urdf/gen3_7dof_vision_drake.urdf'
        model=pin.buildModelFromUrdf(str(urdf));data=model.createData()
        geometry=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.COLLISION,package_dirs=[str(urdf.parent)])
        count=geometry.ngeoms
        q=pin.integrate(model,pin.neutral(model),np.array([0.,.26,3.14,-2.27,0.,.96,1.57]))
        objects=get_obs(ObstacleScene(),[2,0,.5],size=.1)
        results=query_obstacle_distances(model,data,geometry,q,objects)
        self.assertEqual(len(results),count)
        self.assertIn("base_link", [result.robot_body for result in results])
        self.assertTrue(all(np.isfinite(r.distance) and r.distance>0 for r in results))
        self.assertEqual(geometry.ngeoms,count)
        self.assertEqual(len(geometry.collisionPairs),0)
        # Continuous-joint storage must be normalized, not eleven zeros.
        with self.assertRaises(ValueError):query_obstacle_distances(model,data,geometry,np.zeros(model.nq),objects)


if __name__=='__main__':
    unittest.main()
