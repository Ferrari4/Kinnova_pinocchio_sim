"""Run with: python -m unittest discover -s tests -v (no GUI required)."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pinocchio as pin

import data_logger
import main_sim as main_module
from main_sim import kinnova_simulator, SingularityError


class DataLoggerTests(unittest.TestCase):
    def make_sim(self, policy="PD_task", initial="HOME_POSITION", duration=.01):
        sim = kinnova_simulator.__new__(kinnova_simulator)
        sim.urdf = Path(main_module.__file__).resolve().parent / 'robot/urdf/gen3_7dof_vision_drake.urdf'
        sim.model = pin.buildModelFromUrdf(str(sim.urdf))
        sim.data, sim.log_data = sim.model.createData(), sim.model.createData()
        sim.policy, sim.init_config, sim.dt, sim.sim_time = policy, initial, .001, duration
        sim.configure_controller()
        sim.joint = sim.get_intial_joint()
        sim.q = pin.integrate(sim.model, pin.neutral(sim.model), sim.joint)
        sim.v = np.zeros(sim.model.nv)
        sim.tip_frame = sim.model.getFrameId('end_effector_link')
        sim.trajectory = []
        sim.run_metadata = {}
        sim.meshcat_viz = unittest.mock.Mock()
        return sim

    def run_sim(self, sim):
        if sim.policy == "PD_task":
            pin.framesForwardKinematics(sim.model, sim.data, sim.q)
            target = sim.data.oMf[sim.tip_frame].translation.copy()
            target[0] += .02
            velocity = np.zeros(3)
        else:
            target = sim.joint.copy()
            target[1] += .02
            velocity = np.zeros(7)
        with patch('builtins.input', return_value=''), patch('main_sim.time.sleep'), contextlib.redirect_stdout(io.StringIO()):
            sim.simulate(target, velocity)

    def read_export(self, sim, directory):
        with contextlib.redirect_stdout(io.StringIO()):
            paths = data_logger.save_run(sim.trajectory, sim.run_metadata, directory)
        with paths['data'].open(newline='') as f:
            rows = list(csv.DictReader(f))
        with paths['metadata'].open(newline='') as f:
            metadata = {row['parameter']: json.loads(row['value_json']) for row in csv.DictReader(f)}
        return paths, rows, metadata

    def test_complete_run_csv_units_targets_and_final_sample(self):
        sim = self.make_sim()
        self.run_sim(sim)
        self.assertEqual(len(sim.trajectory), 11)
        self.assertAlmostEqual(sim.trajectory[-1]['time'], .01)
        self.assertFalse(sim.trajectory[-1]['command_applied'])
        sample = sim.trajectory[3]
        d = sim.model.createData()
        np.testing.assert_allclose(sample['a'], pin.aba(sim.model, d, sample['configuration'], sample['v'], sample['tau']))
        J = pin.computeFrameJacobian(sim.model, d, sample['configuration'], sim.tip_frame, pin.LOCAL_WORLD_ALIGNED)
        np.testing.assert_allclose(sample['tip_velocity'], J @ sample['v'], atol=1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            _, rows, meta = self.read_export(sim, tmp)
        self.assertEqual(len(rows), 11)
        self.assertEqual(meta['run_status'], 'completed')
        self.assertFalse(meta['reject_run'])
        self.assertFalse(meta['singularity_detected'])
        self.assertEqual(meta['controller'], 'PD_task')
        self.assertEqual(meta['kp'], [50., 50., 50., 2., 2., 2.])
        self.assertEqual(meta['joint_damping_Nms_per_rad'], .2)
        self.assertEqual(len(meta['initial_configuration']), 11)
        self.assertEqual(rows[0]['target_joint_position_rad_j1'], '')
        self.assertIn('tool_rotation_r22', rows[0])
        self.assertIn('tool_acceleration_angular_z_rad_s2', rows[0])
        self.assertIn('requested_torque_Nm_j7', rows[0])
        self.assertEqual(rows[-1]['sample_kind'], 'final_evaluation')
        self.assertEqual(rows[-1]['command_applied'], '0')

    def test_initial_singularity_is_recorded_without_fake_torque(self):
        sim = self.make_sim(initial='VERTICAL_POSITION')
        with self.assertRaises(SingularityError):
            self.run_sim(sim)
        self.assertEqual(len(sim.trajectory), 1)
        with tempfile.TemporaryDirectory() as tmp:
            _, rows, meta = self.read_export(sim, tmp)
        self.assertTrue(meta['singularity_detected'])
        self.assertTrue(meta['reject_run'])
        self.assertEqual(meta['run_status'], 'singularity_stop')
        self.assertEqual(meta['singularity_time_s'], 0.)
        self.assertEqual(rows[0]['run_singularity_detected'], '1')
        self.assertEqual(rows[0]['singularity_detected'], '1')
        self.assertEqual(rows[0]['command_valid'], '0')
        self.assertEqual(rows[0]['input_torque_Nm_j1'], '')
        self.assertEqual(rows[0]['joint_acceleration_rad_s2_j1'], '')
        self.assertNotEqual(rows[0]['tool_position_z_m'], '')

    def test_midrun_singularity_marks_the_whole_run_rejected(self):
        sim = self.make_sim()
        original = sim.step_robot
        def drive_to_singularity(step, advance=True):
            if step == 3:
                sim.q = pin.neutral(sim.model)
            return original(step, advance)
        sim.step_robot = drive_to_singularity
        with self.assertRaises(SingularityError):
            self.run_sim(sim)
        with tempfile.TemporaryDirectory() as tmp:
            _, rows, meta = self.read_export(sim, tmp)
        self.assertEqual(len(rows), 4)
        self.assertTrue(meta['reject_run'])
        self.assertTrue(all(row['run_singularity_detected'] == '1' for row in rows))
        self.assertEqual(rows[0]['singularity_detected'], '0')
        self.assertEqual(rows[-1]['singularity_detected'], '1')

    def test_interruption_and_unrelated_error_are_not_called_singularities(self):
        for exception, status in ((KeyboardInterrupt(), 'interrupted'), (RuntimeError('example failure'), 'failed')):
            with self.subTest(status=status):
                sim = self.make_sim()
                original = sim.step_robot
                def stop(step, advance=True):
                    if step == 2:
                        raise exception
                    return original(step, advance)
                sim.step_robot = stop
                with self.assertRaises(type(exception)):
                    self.run_sim(sim)
                with tempfile.TemporaryDirectory() as tmp:
                    _, rows, meta = self.read_export(sim, tmp)
                self.assertEqual(len(rows), 2)
                self.assertEqual(meta['run_status'], status)
                self.assertFalse(meta['singularity_detected'])
                self.assertTrue(meta['reject_run'])

    def test_joint_policy_and_collision_free_unique_names(self):
        sim = self.make_sim(policy='PD_joint')
        self.run_sim(sim)
        with tempfile.TemporaryDirectory() as tmp:
            one, rows, meta = self.read_export(sim, tmp)
            two, _, _ = self.read_export(sim, tmp)
            self.assertNotEqual(one['data'], two['data'])
            self.assertEqual(len(list(Path(tmp).glob('*.csv'))), 4)
        self.assertEqual(meta['controller'], 'PD_joint')
        self.assertFalse(meta['singularity_guard_enabled'])
        self.assertNotEqual(rows[0]['target_joint_position_rad_j1'], '')

    def test_main_exports_first_step_singularity_even_with_no_plot_samples(self):
        sim = self.make_sim(initial='VERTICAL_POSITION')
        plotting = unittest.mock.Mock()
        with tempfile.TemporaryDirectory() as tmp:
            real_save = data_logger.save_run
            with patch.object(main_module, 'kinnova_simulator', return_value=sim), \
                 patch('builtins.input', return_value=''), \
                 patch.dict('sys.modules', {'plot_trajectory': SimpleNamespace(plot_trajectory=plotting)}), \
                 patch.object(data_logger, 'save_run', side_effect=lambda history, meta: real_save(history, meta, tmp)), \
                 contextlib.redirect_stdout(io.StringIO()):
                main_module.main()
            self.assertEqual(len(list(Path(tmp).glob('*.csv'))), 2)
        plotting.assert_not_called()

    def test_main_csv_survives_plot_failure(self):
        sim = self.make_sim()
        plotting = unittest.mock.Mock(side_effect=RuntimeError('plot failed'))
        with tempfile.TemporaryDirectory() as tmp:
            real_save = data_logger.save_run
            with patch.object(main_module, 'kinnova_simulator', return_value=sim), \
                 patch('builtins.input', return_value=''), patch('main_sim.time.sleep'), \
                 patch.dict('sys.modules', {'plot_trajectory': SimpleNamespace(plot_trajectory=plotting)}), \
                 patch.object(data_logger, 'save_run', side_effect=lambda history, meta: real_save(history, meta, tmp)), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'plot failed'):
                    main_module.main()
            self.assertEqual(len(list(Path(tmp).glob('*.csv'))), 2)
        plotting.assert_called_once()

    def test_empty_run_still_has_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()):
                paths = data_logger.save_run([], {'run_status': 'failed'}, tmp)
            self.assertTrue(paths['data'].is_file())
            self.assertTrue(paths['metadata'].is_file())


if __name__ == '__main__':
    unittest.main()
