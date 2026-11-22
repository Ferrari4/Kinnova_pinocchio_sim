"""
Joint-space trajectory generators with one shared interface.

A "trajectory generator" takes the arm from where it is now (q_current) to a
target joint configuration (q_target) and, on every control cycle, hands the
controller the next desired position, velocity and acceleration to send to the
joints. It spreads the move out over time so the motion stays smooth and inside
the arm's speed / acceleration / jerk limits, instead of jumping to the target.

Two profiles share the exact same calls, so a controller can switch between them
by name:

    gen = make_generator("quintic", dofs=6, dt=0.001,
                         max_velocity=[...], max_acceleration=[...], max_jerk=[...])
    gen.start(q_current, q_target)      # call once at the start of a move
    point = gen.step()                  # call once per control cycle
    # point.q, point.qd, point.qdd are the desired position / velocity / accel.
    # point.done is True once the target is reached.

    "quintic" - 5th-order polynomial, rest to rest. Pure numpy, no extra install.
    "scurve"  - jerk-limited, time-optimal profile from the Ruckig library
                (needs: pip install ruckig).

After the move finishes, step() keeps returning the target with zero velocity and
acceleration, so the controller simply holds the final pose.

Run this file directly to compare the two profiles:

    python trajectory_generators.py

Terms used below:
  dof          - degree of freedom, i.e. one joint. A 6-dof arm has 6 joints.
  jerk         - the rate of change of acceleration. Limiting it avoids jolts
                 that would shake the arm.
  rest-to-rest - the move starts and ends standing still (zero velocity).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Union

import numpy as np


# A limit can be given either as one number for all joints, or one number per
# joint. This alias just keeps the function signatures below short and readable.
Limit = Union[float, Sequence[float], np.ndarray]


class TrajectoryPoint(NamedTuple):
    """
    One sample of the desired motion, returned by step().

    It is a plain tuple with names, so you can still unpack it the old way
    (q, qd, qdd, done = gen.step()) or read the fields by name (point.q).
    """

    q: np.ndarray     # desired joint positions
    qd: np.ndarray    # desired joint velocities
    qdd: np.ndarray   # desired joint accelerations
    done: bool        # True once the move has finished


def _as_joint_vector(value: Limit, dofs: int, name: str) -> np.ndarray:
    """
    Turn a limit or configuration into a 1-D numpy array with one entry per joint.

    Accepts a single number (used for every joint) or a sequence of length dofs.
    Raises a clear error if the length is wrong, so mistakes are caught early.
    """
    array = np.asarray(value, dtype=float)

    # A single number like 2.0 becomes [2.0, 2.0, ...], one entry per joint.
    if array.ndim == 0:
        array = np.full(dofs, float(array))

    if array.shape != (dofs,):
        raise ValueError(f"{name} must have {dofs} entries, got shape {array.shape}")
    return array


class _BaseGenerator:
    """
    Shared setup and the "hold at target" behaviour for both generators.

    The leading underscore means this class is internal: build a generator with
    make_generator() rather than using this directly. QuinticGenerator and
    SCurveGenerator inherit the common parts from here so the code is not
    duplicated in both.
    """

    def __init__(
        self,
        dofs: int,
        dt: float,
        max_velocity: Limit,
        max_acceleration: Limit,
        max_jerk: Limit,
    ) -> None:
        self.dofs = dofs
        self.dt = float(dt)  # control period in seconds (0.001 = a 1 kHz loop)

        # Per-joint limits, each expanded to one value per joint.
        self.max_velocity = _as_joint_vector(max_velocity, dofs, "max_velocity")
        self.max_acceleration = _as_joint_vector(max_acceleration, dofs, "max_acceleration")
        self.max_jerk = _as_joint_vector(max_jerk, dofs, "max_jerk")

        self.duration = 0.0  # how long the current move takes, in seconds
        self._target: np.ndarray | None = None  # target pose, set by start()
        self._done = True  # no move is in progress yet

    @property
    def done(self) -> bool:
        """True when the current move has finished (or none has started)."""
        return self._done

    # Every generator must provide these two methods. The base class only
    # declares them; QuinticGenerator and SCurveGenerator fill them in.
    def start(self, q_current: Limit, q_target: Limit) -> None:
        """Begin a new move from q_current to q_target."""
        raise NotImplementedError

    def step(self) -> TrajectoryPoint:
        """Advance one control cycle and return the next desired point."""
        raise NotImplementedError

    def _hold_at_target(self) -> TrajectoryPoint:
        """Return the target pose with zero velocity and zero acceleration."""
        assert self._target is not None  # start() always sets it before we get here
        zero_velocity = np.zeros(self.dofs)
        zero_acceleration = np.zeros(self.dofs)
        return TrajectoryPoint(self._target.copy(), zero_velocity, zero_acceleration, True)

    def _check_started(self) -> None:
        """Guard against calling step() before start()."""
        if self._target is None:
            raise RuntimeError("call start() before step()")


class QuinticGenerator(_BaseGenerator):
    """
    Rest-to-rest quintic (5th-order polynomial) profile, written in pure numpy.

    The position of each joint follows
        q(s) = q_start + (q_target - q_start) * (10 s^3 - 15 s^4 + 6 s^5)
    where s runs from 0 to 1 as s = t / T  (t = time since the move started,
    T = total move duration). This particular polynomial starts and ends with
    zero velocity AND zero acceleration, which is what makes the motion smooth.

    If you do not pass a duration, T is chosen as the shortest time that still
    keeps every joint within its velocity, acceleration and jerk limits. All
    joints use the same T, so they start and finish together.
    """

    # The normalised shape (a unit move over unit time) has known peak values for
    # its velocity, acceleration and jerk. We use them to find the fastest safe
    # duration. Below, "d" is the move distance of a joint and T is the duration.
    _PEAK_VELOCITY = 1.875          # peak velocity     = _PEAK_VELOCITY     * d / T
    _PEAK_ACCELERATION = 5.7735027  # peak acceleration = _PEAK_ACCELERATION * d / T^2  (= 10 / sqrt(3))
    _PEAK_JERK = 60.0               # peak jerk         = _PEAK_JERK         * d / T^3  (at the two ends)

    def start(self, q_current: Limit, q_target: Limit, duration: float | None = None) -> None:
        """Begin a new move from q_current to q_target. Call once per move."""
        self._q_start = _as_joint_vector(q_current, self.dofs, "q_current")
        self._target = _as_joint_vector(q_target, self.dofs, "q_target")
        self._delta = self._target - self._q_start  # how far each joint moves
        distance = np.abs(self._delta)

        # With no duration given, pick the shortest one that respects every limit.
        if duration is None:
            duration = self._shortest_safe_duration(distance)

        self.duration = float(duration)
        self._elapsed = 0.0  # time since the move started
        self._done = self.duration <= 0.0  # a zero-length move is already done

    def _shortest_safe_duration(self, distance: np.ndarray) -> float:
        """
        Smallest duration T that keeps every joint inside its velocity,
        acceleration and jerk limits.

        Each line below solves "peak value = limit" for T, per joint, using the
        peak constants above. The slowest requirement across all joints and all
        three limits is the one we must obey.
        """
        time_for_velocity = self._PEAK_VELOCITY * distance / self.max_velocity
        time_for_acceleration = np.sqrt(self._PEAK_ACCELERATION * distance / self.max_acceleration)
        time_for_jerk = np.cbrt(self._PEAK_JERK * distance / self.max_jerk)

        return float(np.max([time_for_velocity, time_for_acceleration, time_for_jerk]))

    def step(self) -> TrajectoryPoint:
        """Advance one control cycle and return the next desired point."""
        self._check_started()
        if self._done:
            return self._hold_at_target()

        # Move time forward by one control period.
        self._elapsed += self.dt
        if self._elapsed >= self.duration:
            self._done = True
            return self._hold_at_target()

        # s is "fraction of the move completed", from 0 to 1.
        T = self.duration
        s = self._elapsed / T

        # The quintic shape and its first two time-derivatives (unit move).
        position_shape = 10 * s**3 - 15 * s**4 + 6 * s**5
        velocity_shape = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
        acceleration_shape = (60 * s - 180 * s**2 + 120 * s**3) / T**2

        # Scale the unit shape by each joint's actual move distance (self._delta).
        q = self._q_start + self._delta * position_shape
        qd = self._delta * velocity_shape
        qdd = self._delta * acceleration_shape
        return TrajectoryPoint(q, qd, qdd, False)


class SCurveGenerator(_BaseGenerator):
    """
    Jerk-limited S-curve profile from the Ruckig library.

    For the given velocity, acceleration and jerk limits this is time-optimal
    (as fast as possible without breaking a limit), and all joints stay in sync.
    Ruckig does the heavy lifting; this class just feeds it the current state each
    cycle and reads back the next one.

    Unlike the quintic, start() may be called in the middle of a motion to aim at
    a new target: the new profile continues smoothly from the current state.
    """

    def __init__(
        self,
        dofs: int,
        dt: float,
        max_velocity: Limit,
        max_acceleration: Limit,
        max_jerk: Limit,
    ) -> None:
        super().__init__(dofs, dt, max_velocity, max_acceleration, max_jerk)

        # Ruckig is an optional dependency. Import it here (not at the top of the
        # file) so the quintic generator still works when Ruckig is not installed.
        try:
            from ruckig import InputParameter, OutputParameter, Result, Ruckig
        except ImportError as error:
            raise ImportError("the scurve generator needs Ruckig: pip install ruckig") from error

        self._Result = Result  # the result enum we compare against in step()

        # Ruckig's three working objects: the solver, its input, and its output.
        self._solver = Ruckig(dofs, self.dt)
        self._input = InputParameter(dofs)
        self._output = OutputParameter(dofs)

        # The limits stay fixed for the life of this generator.
        self._input.max_velocity = self.max_velocity.tolist()
        self._input.max_acceleration = self.max_acceleration.tolist()
        self._input.max_jerk = self.max_jerk.tolist()

    def start(
        self,
        q_current: Limit,
        q_target: Limit,
        qd_current: Limit | None = None,
        qdd_current: Limit | None = None,
    ) -> None:
        """
        Begin (or re-aim) a move toward q_target.

        qd_current / qdd_current are the current velocity and acceleration. They
        default to zero (starting from rest), but you can pass the real values to
        retarget smoothly while the arm is already moving.
        """
        zeros = [0.0] * self.dofs
        self._target = _as_joint_vector(q_target, self.dofs, "q_target")

        # Tell Ruckig where we are right now.
        self._input.current_position = _as_joint_vector(q_current, self.dofs, "q_current").tolist()
        if qd_current is None:
            self._input.current_velocity = zeros
        else:
            self._input.current_velocity = _as_joint_vector(qd_current, self.dofs, "qd_current").tolist()
        if qdd_current is None:
            self._input.current_acceleration = zeros
        else:
            self._input.current_acceleration = _as_joint_vector(qdd_current, self.dofs, "qdd_current").tolist()

        # Tell Ruckig where we want to end up: at the target, standing still.
        self._input.target_position = self._target.tolist()
        self._input.target_velocity = zeros
        self._input.target_acceleration = zeros

        self.duration = 0.0
        self._done = False

    def step(self) -> TrajectoryPoint:
        """Advance one control cycle and return the next desired point."""
        self._check_started()
        if self._done:
            return self._hold_at_target()

        # Ask Ruckig for the next state along the optimal trajectory.
        result = self._solver.update(self._input, self._output)
        if result not in (self._Result.Working, self._Result.Finished):
            raise RuntimeError(f"Ruckig failed: {result}")

        self.duration = self._output.trajectory.duration
        q = np.array(self._output.new_position)
        qd = np.array(self._output.new_velocity)
        qdd = np.array(self._output.new_acceleration)

        # Feed this cycle's output back in as next cycle's starting state.
        self._output.pass_to_input(self._input)

        if result == self._Result.Finished:
            self._done = True
        return TrajectoryPoint(q, qd, qdd, self._done)


# Maps the name you pass to make_generator() to the class that implements it.
_GENERATORS = {
    "quintic": QuinticGenerator,
    "scurve": SCurveGenerator,
}


def make_generator(
    kind: str,
    dofs: int,
    dt: float,
    max_velocity: Limit,
    max_acceleration: Limit,
    max_jerk: Limit,
) -> _BaseGenerator:
    """
    Build a generator by name.

    kind is "quintic" or "scurve". Each limit may be a single number (same for
    every joint) or one value per joint.
    """
    if kind not in _GENERATORS:
        raise ValueError(f"unknown generator {kind!r}; choose from {sorted(_GENERATORS)}")

    generator_class = _GENERATORS[kind]
    return generator_class(dofs, dt, max_velocity, max_acceleration, max_jerk)


def rollout(
    gen: _BaseGenerator,
    q_start: Limit,
    q_target: Limit,
    hold_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run a whole move offline, with no real robot, for testing or plotting.

    Returns four arrays with one row per control cycle: the time stamps t and the
    desired positions, velocities and accelerations. hold_steps adds extra cycles
    at the end that just hold the target, handy for seeing the final settle.
    """
    gen.start(q_start, q_target)

    positions = []
    velocities = []
    accelerations = []

    # Run until the move reports that it is done.
    done = False
    while not done:
        point = gen.step()
        positions.append(point.q)
        velocities.append(point.qd)
        accelerations.append(point.qdd)
        done = point.done

    # Optionally keep holding the target for a few more cycles.
    for _ in range(hold_steps):
        point = gen.step()
        positions.append(point.q)
        velocities.append(point.qd)
        accelerations.append(point.qdd)

    # One time stamp per stored cycle: dt, 2*dt, 3*dt, ...
    number_of_cycles = len(positions)
    t = gen.dt * np.arange(1, number_of_cycles + 1)

    return t, np.array(positions), np.array(velocities), np.array(accelerations)


if __name__ == "__main__":
    # A small 3-joint example comparing the two profiles under the same limits.
    DOFS = 3
    DT = 0.001  # 1 kHz control loop
    LIMITS = dict(max_velocity=2.0, max_acceleration=5.0, max_jerk=50.0)
    Q_START = [0.0, 0.0, 0.0]
    Q_TARGET = [1.5, -0.8, 0.3]

    results = {}
    for kind in ("quintic", "scurve"):
        gen = make_generator(kind, DOFS, DT, **LIMITS)
        t, q, qd, qdd = rollout(gen, Q_START, Q_TARGET)

        # jerk is the change in acceleration from one cycle to the next, per second.
        jerk = np.diff(qdd, axis=0) / DT
        results[kind] = (t, q, qd, qdd)

        final_error = np.abs(q[-1] - Q_TARGET).max()
        print(
            f"{kind:8s} duration {t[-1]:.3f} s | "
            f"peak vel {np.abs(qd).max():.3f} | "
            f"peak acc {np.abs(qdd).max():.3f} | "
            f"peak jerk {np.abs(jerk).max():.1f} | "
            f"final error {final_error:.2e}"
        )

    # Plot joint 1 for both profiles, if matplotlib is available.
    try:
        import matplotlib
        matplotlib.use("Agg")  # save to a file without needing a screen
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
    else:
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
        for kind, (t, q, qd, qdd) in results.items():
            for ax, data in zip(axes, (q, qd, qdd)):
                ax.plot(t, data[:, 0], label=kind)
        for ax, label in zip(axes, ("position", "velocity", "acceleration")):
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
        axes[0].legend()
        axes[0].set_title("Joint 1: quintic vs S-curve, same limits")
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig("trajectory_comparison.png", dpi=120)
        print("saved trajectory_comparison.png")