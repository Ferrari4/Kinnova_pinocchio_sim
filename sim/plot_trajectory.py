
from pathlib import Path

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np

def plot_trajectory(trajectory, *, output_dir=None):
    """Create joint-motion, joint-torque, and Cartesian tip-motion figures.

    Save PNGs at 300 dpi in output_dir (default: plots/ beside this file).
    Returns a dictionary of saved paths. Opens no windows and closes figures
    after saving. This function does not alter the trajectory.
    """
    samples = list(trajectory)
    if not samples:
        raise ValueError("trajectory must contain at least one sample")

    widths = {"q": 7, "v": 7, "a": 7, "tau": 7, "position": 3,
              "tip_velocity": 6, "tip_acceleration": 6}
    try:
        time = np.asarray([sample["time"] for sample in samples], dtype=float)
        data = {key: np.asarray([sample[key] for sample in samples], dtype=float)
                for key in widths}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid trajectory sample: {exc}") from exc
    if time.shape != (len(samples),) or not np.all(np.isfinite(time)):
        raise ValueError("Sample times must be finite scalars")
    if np.any(np.diff(time) < 0):
        raise ValueError("Sample times must be in chronological order")
    for key, width in widths.items():
        if data[key].shape != (len(samples), width):
            raise ValueError(f"{key} must have {width} values per sample")
        if not np.all(np.isfinite(data[key])):
            raise ValueError(f"{key} contains nonfinite values")

    if all("target_position" in sample for sample in samples):
        data["target_position"] = np.asarray([s["target_position"] for s in samples], dtype=float)
        if data["target_position"].shape != (len(samples), 3) or not np.all(np.isfinite(data["target_position"])):
            raise ValueError("target_position must have three finite values per sample")
    # Continuous-joint atan2 coordinates wrap at +/- pi. Plot their smooth
    # physical angle history; the simulation always retains the original q.
    data["q"] = np.unwrap(data["q"], axis=0)

    joint_colors = ("blue", "purple", "orange", "green", "red", "brown", "cyan")
    joint_labels = [f"Joint {i}" for i in range(1, 8)]

    def plot_components(ax, values, colors, labels):
        for index, (color, label) in enumerate(zip(colors, labels)):
            ax.plot(time, values[:, index], color=color, label=label,
                    linewidth=1.3)
        ax.grid(True, alpha=0.25)
        if len(time) > 1 and time[-1] > time[0]:
            ax.set_xlim(time[0], time[-1])

    def finish(fig, axes, title, columns):
        fig.suptitle(title, y=0.99)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=columns,
                   bbox_to_anchor=(0.5, 0.955), frameon=False)
        axes[-1].set_xlabel("Simulation time (s)")
        fig.tight_layout(rect=(0, 0, 1, 0.90))

    fig_joints, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
    for ax, key, label in zip(axes, ("q", "v", "a"),
                             ("Joint position (rad)", "Joint velocity (rad/s)",
                              "Joint acceleration (rad/s²)")):
        plot_components(ax, data[key], joint_colors, joint_labels)
        ax.set_ylabel(label)
    finish(fig_joints, axes, "Figure 1: Joint motion", 7)

    fig_torque, ax = plt.subplots(figsize=(12, 5))
    plot_components(ax, data["tau"], joint_colors, joint_labels)
    ax.set_ylabel("Actuator torque (N·m)")
    finish(fig_torque, [ax], "Figure 2: Joint input torques", 7)

    fig_tip, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
    # Pinocchio stores linear components first; take Cartesian translation.
    tip_values = (data["position"], data["tip_velocity"][:, :3],
                  data["tip_acceleration"][:, :3])
    for ax, values, label in zip(axes, tip_values,
                                ("Tip position (m)", "Tip velocity (m/s)",
                                 "Tip acceleration (m/s²)")):
        plot_components(ax, values, joint_colors[:3], ("x", "y", "z"))
        ax.set_ylabel(label)
    if "target_position" in data:
        for index, (color, label) in enumerate(zip(joint_colors[:3], ("x", "y", "z"))):
            axes[0].plot(time, data["target_position"][:, index], color=color,
                         linestyle="--", linewidth=1.0, label=f"{label} target")
    finish(fig_tip, axes, "Figure 3: Tip translation in world coordinates", 3)

    figures = {"joints": fig_joints, "torque": fig_torque, "tip": fig_tip}
    destination = (Path(output_dir) if output_dir is not None
                   else Path(__file__).resolve().parent / "plots")
    filenames = {"joints": "figure_1_joint_motion.png",
                 "torque": "figure_2_joint_torques.png",
                 "tip": "figure_3_tip_motion.png"}
    # Older trajectories without barrier diagnostics retain their three plots.
    barrier_fields = (
        ("h_geo", "Geometric margin h_geo (m²)"),
        ("H", "Energy-augmented barrier H"),
        ("cbf_residual", "CBF residual (dH/dt + gain × H)"),
    )
    available = [(key, label) for key, label in barrier_fields
                 if any(key in sample for sample in samples)]
    if available:
        fig_barrier, axes = plt.subplots(
            len(available), 1, sharex=True,
            figsize=(12, 3 * len(available)), squeeze=False,
        )
        axes = axes[:, 0]
        for ax, (key, label) in zip(axes, available):
            values = np.asarray([s.get(key, np.nan) for s in samples], dtype=float)
            ax.plot(time, values, label=key, linewidth=1.3)
            ax.axhline(0.0, color="black", linestyle="--", linewidth=1,
                       label="Zero boundary")
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.25)
        finish(fig_barrier, axes, "Figure 4: Safety barrier diagnostics", 2)
        figures["barrier"] = fig_barrier
        filenames["barrier"] = "figure_4_safety_barrier.png"

    paths = {}
    xyz = data["position"]
    fig_path = plt.figure(figsize=(8, 7))
    ax = fig_path.add_subplot(111, projection="3d")

    ax.plot(*xyz.T, color="tab:blue", linewidth=1.5, label="Tool path")
    ax.scatter(*xyz[0], color="tab:green", marker="o", s=50, label="Start")
    ax.scatter(*xyz[-1], color="tab:red", marker="x", s=60, label="End")

    ax.set(
        title="Figure 5: Tool path in world coordinates",
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
    )
    ax.set_aspect("equal")
    ax.legend()
    fig_path.tight_layout()

    figures["tool_path"] = fig_path
    filenames["tool_path"] = "figure_5_tool_path_3d.png"
    try:
        destination.mkdir(parents=True, exist_ok=True)
        # Preserve raw samples, including the original configuration storage.
        # Unwrapping above only affects the figures.
        raw = {key: np.asarray([s[key] for s in samples]) for key in samples[0]}
        np.savez_compressed(destination / "simulation_data.npz", **raw)
        for key, fig in figures.items():
            path = destination / filenames[key]
            fig.savefig(path, dpi=300)
            paths[key] = path
            print(f"Saved plot: {path}")
    finally:
        for fig in figures.values():
            plt.close(fig)
    return paths


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "plots/simulation_data.npz")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
        trajectory = [{key: values[i].copy() for key, values in arrays.items()}
                      for i in range(len(arrays["time"]))]
    plot_trajectory(trajectory, output_dir=args.output_dir)
