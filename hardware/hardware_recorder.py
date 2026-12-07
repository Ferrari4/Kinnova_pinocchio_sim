"""Record received hardware states and save CSVs/plots after control stops."""

import csv
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pinocchio as pin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'sim'))
from csv_writter import save_run

# Width of the moving average applied to both acceleration signals. Measured
# acceleration is the time derivative of encoder velocity, which is too noisy
# to read at 1 kHz without smoothing.
ACCELERATION_FILTER_WINDOW_S = 0.020


def _moving_average(values, window):
    """Centred moving average down each column, ignoring NaN entries."""
    kernel = np.ones(window)
    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0)
    out = np.full(values.shape, np.nan)
    for j in range(values.shape[1]):
        count = np.convolve(valid[:, j].astype(float), kernel, mode='same')
        total = np.convolve(filled[:, j], kernel, mode='same')
        keep = valid[:, j] & (count > 0)
        out[keep, j] = total[keep] / count[keep]
    return out


class HardwareRunRecorder:
    def __init__(self, sim):
        self.samples = []
        self.feedback_rows = []
        self.model = sim.model
        self.measured_acceleration = None
        self.predicted_acceleration = None
        self.status = 'running'
        self.error = None
        self.metadata = dict(
            source='kinova_hardware', controller=sim.policy,
            started_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
            requested_duration_s=sim.sim_time, requested_sample_interval_s=sim.dt,
            kp=np.asarray(sim.tune[0]).copy(), kd=np.asarray(sim.tune[1]).copy(),
            joint_damping_Nms_per_rad=sim.joint_damping,
            torque_limits_Nm=sim.model.effortLimit.copy(),
            gravity_world_m_s2=sim.model.gravity.linear.copy(),
            urdf_path=str(sim.urdf), safety_filter_enabled=False,
            target_tool_pose=sim.goal_tool_pose.copy(),
            target_tool_velocity=sim.goal_tool_vel.copy(),
            time_semantics='Host monotonic elapsed time when feedback was received; not robot timestamp.',
            command_semantics='Command in each response row was sent before that row feedback; command_time_s records send start.',
            command_applied_semantics='True means cyclic response received, not proof torque was physically achieved.',
            measured_torque_semantics='Raw Kortex joint sensor torque; sign not corrected to command convention.',
            acceleration_semantics='Filled in after the run; see add_accelerations.',
            frames=f'CSV tool pose is URDF {sim.model.frames[sim.tip_frame].name} in model base. Feedback CSV tool point is configured robot tool in robot base.',
        )

    def record(self, sim, feedback, elapsed, *, tau=None, requested=None, command_time=None):
        """sim.q/v must already contain this feedback's measured state."""
        data = sim.log_data
        pin.forwardKinematics(sim.model, data, sim.q, sim.v)
        pin.updateFramePlacements(sim.model, data)
        pose = data.oMf[sim.tip_frame].homogeneous.copy()
        tip_velocity = pin.getFrameVelocity(
            sim.model, data, sim.tip_frame, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ).vector.copy()
        gravity = pin.computeGeneralizedGravity(sim.model, data, sim.q).copy()
        unavailable = np.full(sim.model.nv, np.nan)
        has_command = tau is not None
        self.samples.append(dict(
            time=float(elapsed), wall_time_s=float(elapsed),
            sample_kind='cyclic_response' if has_command else 'initial_feedback',
            command_valid=has_command, command_applied=has_command,
            singularity_detected=False, guard_enabled=sim.policy == 'PD_task',
            singularity_threshold=sim.singularity_threshold,
            q=sim.joint_angles(sim.q).copy(), configuration=sim.q.copy(), v=sim.v.copy(),
            a=unavailable.copy(), tau=np.asarray(tau).copy() if has_command else unavailable.copy(),
            tau_requested=np.asarray(requested).copy() if requested is not None else unavailable.copy(),
            gravity=gravity, position=pose[:3, 3].copy(), tool_pose=pose,
            tip_velocity=tip_velocity, tip_acceleration=np.full(6, np.nan),
            target_position=sim.goal_tool_pose[:3, 3].copy(), target_tool_pose=sim.goal_tool_pose.copy(),
            target_tool_velocity=sim.goal_tool_vel.copy(),
            target_joint_position=sim.goal_pos.copy() if sim.policy == 'PD_joint' else unavailable.copy(),
            target_joint_velocity=sim.goal_vel.copy() if sim.policy == 'PD_joint' else unavailable.copy(),
        ))
        row = dict(time_s=float(elapsed), command_time_s=command_time,
                   arm_voltage_V=feedback.base.arm_voltage,
                   base_fault_bank_a=feedback.base.fault_bank_a,
                   base_fault_bank_b=feedback.base.fault_bank_b)
        for axis in 'xyz':
            row[f'robot_tool_position_{axis}_m'] = getattr(feedback.base, f'tool_pose_{axis}')
            row[f'base_imu_acceleration_{axis}_m_s2'] = getattr(
                feedback.base, f'imu_acceleration_{axis}'
            )
            row[f'wrist_imu_acceleration_{axis}_m_s2'] = (
                getattr(feedback.interconnect, f'imu_acceleration_{axis}')
                if feedback.HasField('interconnect') else None
            )
        for i, actuator in enumerate(feedback.actuators, 1):
            row[f'measured_torque_Nm_j{i}'] = actuator.torque
            row[f'raw_position_deg_j{i}'] = actuator.position
            row[f'raw_velocity_deg_s_j{i}'] = actuator.velocity
            row[f'fault_bank_a_j{i}'] = actuator.fault_bank_a
            row[f'fault_bank_b_j{i}'] = actuator.fault_bank_b
        self.feedback_rows.append(row)

    def add_accelerations(self):
        """Fill in measured and model-predicted joint acceleration after the run.

        Measured: time derivative of the encoder velocity.
        Predicted: what the model says the sent torque should produce from the
        measured state (forward dynamics). The arm has no acceleration command,
        so this is the "requested" side of the comparison.
        Both are smoothed with the same moving average so they stay aligned.
        """
        t = np.array([s['time'] for s in self.samples])
        if len(t) < 3 or np.any(np.diff(t) <= 0):
            return
        velocity = np.array([s['v'] for s in self.samples])
        measured = np.gradient(velocity, t, axis=0)

        data = self.model.createData()
        predicted = np.full(velocity.shape, np.nan)
        for k, sample in enumerate(self.samples):
            if sample['command_valid']:
                predicted[k] = pin.aba(self.model, data, sample['configuration'],
                                       sample['v'], sample['tau'])

        window = max(1, int(round(ACCELERATION_FILTER_WINDOW_S / np.median(np.diff(t)))))
        window += (window + 1) % 2     # odd, so the average is centred
        measured = _moving_average(measured, window)
        predicted = _moving_average(predicted, window)

        for k, (sample, row) in enumerate(zip(self.samples, self.feedback_rows)):
            sample['a'] = measured[k]
            for j in range(self.model.nv):
                row[f'model_predicted_acceleration_rad_s2_j{j + 1}'] = (
                    predicted[k, j] if np.isfinite(predicted[k, j]) else None
                )
        self.measured_acceleration = measured
        self.predicted_acceleration = predicted
        self.metadata.update(
            acceleration_semantics='joint_acceleration columns are the time derivative of encoder velocity, '
            'not a sensor reading. model_predicted_acceleration columns (feedback CSV) are forward dynamics '
            'of the sent torque at the measured state. Both use the same centred moving average. '
            'Tool-origin acceleration stays blank. Raw base/wrist IMU linear acceleration is recorded '
            'separately in sensor axes without gravity removal.',
            acceleration_filter_window_s=ACCELERATION_FILTER_WINDOW_S,
            acceleration_filter_window_samples=window,
        )

    def finish(self, status, error=None):
        self.status = status
        if error is not None:
            self.error = f'{type(error).__name__}: {error}'

    def save(self, *, output_dir=None, plots_dir=None):
        try:
            self.add_accelerations()
        except Exception as error:
            # Never lose the run data over a derived quantity.
            print(f'Acceleration post-processing failed: {type(error).__name__}: {error}')
        metadata = dict(self.metadata, run_status=self.status,
                        singularity_detected=self.status == 'singularity_stop',
                        stop_reason=self.error or self.status,
                        actual_recorded_duration_s=self.samples[-1]['time'] if self.samples else 0.)
        paths = save_run(
            self.samples, metadata,
            output_dir=output_dir or PROJECT_ROOT / 'logs/hardware',
        )
        if not self.samples:
            return paths
        feedback_path = paths['data'].with_name(paths['data'].stem + '_hardware_feedback.csv')
        with feedback_path.open('x', newline='', encoding='utf-8') as output:
            writer = csv.DictWriter(output, fieldnames=list(self.feedback_rows[0]))
            writer.writeheader()
            writer.writerows(self.feedback_rows)
        paths['feedback'] = feedback_path
        print(f'Saved measured hardware feedback: {feedback_path}')
        destination = Path(plots_dir) if plots_dir else PROJECT_ROOT / 'plots/hardware' / paths['data'].stem
        try:
            paths['plots'] = self.plot(destination)
        except Exception as error:
            # Preserve CSV output even if plotting fails.
            print(f'CSV saved; hardware plotting failed: {type(error).__name__}: {error}')
        return paths

    def plot(self, destination):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        destination.mkdir(parents=True, exist_ok=True)
        t = np.array([s['time'] for s in self.samples])
        figures = {}
        paths = {}
        try:
            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 8))
            figures['joint_motion'] = fig
            for ax, key, label in zip(axes, ('q', 'v'), ('Position (rad)', 'Velocity (rad/s)')):
                values = np.array([s[key] for s in self.samples])
                if key == 'q':
                    values = np.unwrap(values, axis=0)
                for j in range(7):
                    ax.plot(t, values[:, j], label=f'Joint {j+1}')
                ax.set_ylabel(label)
                ax.grid(alpha=.25)
            axes[0].legend(ncol=4)
            axes[-1].set_xlabel('Elapsed time (s)')
            fig.suptitle('Hardware joint motion from encoder feedback')

            fig, axes = plt.subplots(4, 2, sharex=True, figsize=(12, 12))
            figures['joint_torque'] = fig
            commands = np.array([s['tau'] for s in self.samples])
            measured = np.array([[r[f'measured_torque_Nm_j{j+1}'] for j in range(7)] for r in self.feedback_rows])
            for j, ax in enumerate(axes.flat):
                if j == 7:
                    ax.set_visible(False)
                    continue
                ax.plot(t, commands[:, j], label='Sent command')
                ax.plot(t, measured[:, j], label='Raw measured torque')
                ax.set_title(f'Joint {j+1}')
                ax.set_ylabel('Torque (Nm)')
                ax.set_xlabel('Elapsed time (s)')
                ax.grid(alpha=.25)
            axes[0, 0].legend()
            fig.suptitle('Commanded and measured torque (sign conventions may differ)')

            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 8))
            figures['cartesian_tracking'] = fig
            positions = np.array([s['position'] for s in self.samples])
            targets = np.array([s['target_position'] for s in self.samples])
            for j, axis in enumerate('xyz'):
                line, = axes[0].plot(t, positions[:, j], label=f'{axis} measured-state FK')
                axes[0].plot(t, targets[:, j], '--', color=line.get_color(), label=f'{axis} target')
            axes[0].set_ylabel('Position (m)')
            axes[0].legend(ncol=2, fontsize=8, loc='upper left')
            axes[1].plot(t, np.linalg.norm(positions - targets, axis=1) * 1000)
            axes[1].set_ylabel('Position error norm (mm)')
            axes[1].set_xlabel('Elapsed time (s)')
            for ax in axes:
                ax.grid(alpha=.25)
            fig.suptitle('URDF end-effector tracking in model base frame')

            if self.measured_acceleration is not None:
                fig, axes = plt.subplots(4, 2, sharex=True, figsize=(12, 12))
                figures['joint_acceleration'] = fig
                for j, ax in enumerate(axes.flat):
                    if j == 7:
                        ax.set_visible(False)
                        continue
                    ax.plot(t, self.predicted_acceleration[:, j], label='Model-predicted from sent torque')
                    ax.plot(t, self.measured_acceleration[:, j], label='Measured (from encoder velocity)')
                    ax.set_title(f'Joint {j+1}')
                    ax.set_ylabel('Acceleration (rad/s²)')
                    ax.set_xlabel('Elapsed time (s)')
                    ax.grid(alpha=.25)
                axes[0, 0].legend()
                fig.suptitle('Joint acceleration: model prediction vs hardware '
                             f'({ACCELERATION_FILTER_WINDOW_S * 1000:.0f} ms moving average)')

            for name, fig in figures.items():
                fig.tight_layout(rect=(0, 0, 1, .95))
                path = destination / f'{name}.png'
                fig.savefig(path, dpi=180)
                paths[name] = path
                print(f'Saved hardware plot: {path}')
        finally:
            for fig in figures.values():
                plt.close(fig)
        return paths
