"""Save simulator history and run settings to uniquely named CSV files.

No robotics or plotting dependencies. Positions are metres, joint angles
radians, angular velocities rad/s, accelerations per second squared, and
joint torques N m. Tool vectors are [linear; angular] in world axes at the
tool origin. Rotation matrices are stored row by row. Empty numeric cells
mean unavailable, especially on a rejected command at a singularity.
"""
import csv
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np


TIMEZONE = ZoneInfo("America/New_York")


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    return value


def _sample_row(sample, run_id, metadata):
    row = dict(run_id=run_id, controller=metadata.get("controller"),
               run_status=metadata.get("run_status"),
               run_singularity_detected=metadata.get("singularity_detected", False),
               reject_run=metadata.get("reject_run", True))
    for key in ("time", "wall_time_s", "sample_kind", "command_valid", "command_applied", "singularity_detected",
                "sigma_min", "singularity_threshold", "guard_enabled",
                "h_geo", "H", "cbf_residual"):
        row[key] = sample.get(key)

    joint_fields = {
        "joint_position_rad": "q", "joint_position_unwrapped_rad": "q_unwrapped",
        "joint_velocity_rad_s": "v", "joint_acceleration_rad_s2": "a",
        "input_torque_Nm": "tau", "requested_torque_Nm": "tau_requested",
        "gravity_compensation_Nm": "gravity",
        "target_joint_position_rad": "target_joint_position",
        "target_joint_velocity_rad_s": "target_joint_velocity",
    }
    for prefix, key in joint_fields.items():
        values = np.asarray(sample.get(key, np.full(7, np.nan))).reshape(-1)
        if values.shape != (7,):
            raise ValueError(f"{key} must contain seven values")
        for index, value in enumerate(values, 1):
            row[f"{prefix}_j{index}"] = value

    config = np.asarray(sample["configuration"]).reshape(-1)
    for index, value in enumerate(config):
        row[f"configuration_q{index}"] = value

    for prefix, key in (("tool", "tool_pose"), ("target_tool", "target_tool_pose")):
        pose = np.asarray(sample[key])
        if pose.shape != (4, 4):
            raise ValueError(f"{key} must be a 4 x 4 matrix")
        for i, axis in enumerate("xyz"):
            row[f"{prefix}_position_{axis}_m"] = pose[i, 3]
        for i in range(3):
            for j in range(3):
                row[f"{prefix}_rotation_r{i}{j}"] = pose[i, j]

    for prefix, key, linear_unit, angular_unit in (
        ("tool_velocity", "tip_velocity", "m_s", "rad_s"),
        ("tool_acceleration", "tip_acceleration", "m_s2", "rad_s2"),
        ("target_tool_velocity", "target_tool_velocity", "m_s", "rad_s"),
    ):
        values = np.asarray(sample[key]).reshape(-1)
        if values.shape != (6,):
            raise ValueError(f"{key} must contain six values")
        for i, axis in enumerate("xyz"):
            row[f"{prefix}_linear_{axis}_{linear_unit}"] = values[i]
            row[f"{prefix}_angular_{axis}_{angular_unit}"] = values[i + 3]
    return {key: _cell(value) for key, value in row.items()}


def save_run(trajectory, metadata, output_dir=None):
    """Write sample and metadata CSVs, including stopped/empty runs.

    Each filename contains New York date/time, microseconds and a random
    suffix. Exclusive creation prevents an existing run being overwritten.
    Metadata values are JSON inside CSV cells, preserving arrays and types.
    """
    samples = list(trajectory)
    metadata = dict(metadata)
    metadata["singularity_detected"] = bool(
        metadata.get("singularity_detected", False) or
        any(s.get("singularity_detected", False) for s in samples))
    metadata["reject_run"] = bool(metadata["singularity_detected"] or
                                  metadata.get("run_status") != "completed")
    metadata["sample_count"] = len(samples)
    metadata["valid_command_samples"] = sum(bool(s.get("command_valid", False)) for s in samples)
    metadata["csv_schema_version"] = 1
    metadata["saved_at"] = datetime.now(TIMEZONE).isoformat()
    metadata["filename_timezone"] = "America/New_York"
    run_id = datetime.now(TIMEZONE).strftime("%Y-%m-%d_%H-%M-%S_%f") + "_" + uuid4().hex[:8]
    metadata["run_id"] = run_id

    # Keep principal angles as well as continuous histories for comparison.
    if samples:
        unwrapped = np.unwrap(np.asarray([s["q"] for s in samples]), axis=0)
        rows = [_sample_row(dict(s, q_unwrapped=q), run_id, metadata)
                for s, q in zip(samples, unwrapped)]
        fieldnames = list(rows[0])
        if any(list(row) != fieldnames for row in rows):
            raise ValueError("All samples must use the same column schema")
    else:
        rows = []
        fieldnames = ["run_id", "controller", "run_status", "run_singularity_detected",
                      "reject_run", "time", "command_valid"]

    destination = (Path(output_dir) if output_dir is not None
                   else Path(__file__).resolve().parent / "logs")
    destination.mkdir(parents=True, exist_ok=True)
    data_path = destination / f"run_{run_id}.csv"
    metadata_path = destination / f"run_{run_id}_metadata.csv"
    with data_path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with metadata_path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["parameter", "value_json"])
        for key, value in metadata.items():
            writer.writerow([key, json.dumps(_jsonable(value), allow_nan=False)])
    print(f"Saved data: {data_path}")
    print(f"Saved settings: {metadata_path}")
    return {"data": data_path, "metadata": metadata_path}
