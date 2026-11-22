"""
Joint-space trajectory generators with a common interface.

Two profiles, same calls, so a controller can switch between them by name:

    gen = make_generator("quintic", dofs=6, dt=0.001,
                         max_velocity=[...], max_acceleration=[...], max_jerk=[...])
    gen.start(q_measured, q_target)          # once per move
    q_des, qd_des, qdd_des, done = gen.step()  # once per control cycle

    "quintic" - 5th-order polynomial, rest to rest. Pure numpy.
    "scurve"  - jerk-limited, time-optimal profile from Ruckig (pip install ruckig).

After the move finishes, step() keeps returning the target with zero velocity
and acceleration, so the controller holds the final pose.

Run this file directly to compare the two profiles:

    python trajectory_generators.py
"""

import numpy as np


def _as_array(value, dofs, name):
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(dofs, float(arr))
    if arr.shape != (dofs,):
        raise ValueError(f"{name} must have {dofs} entries, got shape {arr.shape}")
    return arr


class _Generator:
    """Shared setup and the hold-at-target behaviour."""

    def __init__(self, dofs, dt, max_velocity, max_acceleration, max_jerk):
        self.dofs = dofs
        self.dt = float(dt)
        self.max_velocity = _as_array(max_velocity, dofs, "max_velocity")
        self.max_acceleration = _as_array(max_acceleration, dofs, "max_acceleration")
        self.max_jerk = _as_array(max_jerk, dofs, "max_jerk")
        self.duration = 0.0
        self._target = None
        self._done = True

    @property
    def done(self):
        return self._done

    def _hold(self):
        zeros = np.zeros(self.dofs)
        return self._target.copy(), zeros, zeros.copy(), True

    def _check_started(self):
        if self._target is None:
            raise RuntimeError("call start() before step()")


class QuinticGenerator(_Generator):
    """
    Rest-to-rest quintic: q(s) = q0 + (qf - q0) * (10 s^3 - 15 s^4 + 6 s^5), s = t / T.

    Velocity and acceleration are zero at both ends. If no duration is given,
    T is the shortest time that keeps every joint inside its velocity,
    acceleration and jerk limits. All joints share the same T.
    """

    # Peak values of the normalised profile and its derivatives.
    _PEAK_VEL = 1.875        # * d / T
    _PEAK_ACC = 5.7735027    # * d / T^2   (10 / sqrt(3))
    _PEAK_JERK = 60.0        # * d / T^3   (at the two ends)

    def start(self, q_current, q_target, duration=None):
        self._q0 = _as_array(q_current, self.dofs, "q_current")
        self._target = _as_array(q_target, self.dofs, "q_target")
        self._delta = self._target - self._q0
        dist = np.abs(self._delta)

        if duration is None:
            t_vel = self._PEAK_VEL * dist / self.max_velocity
            t_acc = np.sqrt(self._PEAK_ACC * dist / self.max_acceleration)
            t_jerk = np.cbrt(self._PEAK_JERK * dist / self.max_jerk)
            duration = float(np.max([t_vel, t_acc, t_jerk]))

        self.duration = float(duration)
        self._t = 0.0
        self._done = self.duration <= 0.0

    def step(self):
        self._check_started()
        if self._done:
            return self._hold()

        self._t += self.dt
        if self._t >= self.duration:
            self._done = True
            return self._hold()

        T = self.duration
        s = self._t / T
        pos = 10 * s**3 - 15 * s**4 + 6 * s**5
        vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
        acc = (60 * s - 180 * s**2 + 120 * s**3) / T**2
        return (self._q0 + self._delta * pos,
                self._delta * vel,
                self._delta * acc,
                False)


class SCurveGenerator(_Generator):
    """
    Jerk-limited S-curve from Ruckig. Time-optimal under the velocity,
    acceleration and jerk limits, with all joints synchronised.

    Unlike the quintic, start() may be called mid-motion to retarget: the new
    profile continues from the current reference state.
    """

    def __init__(self, dofs, dt, max_velocity, max_acceleration, max_jerk):
        super().__init__(dofs, dt, max_velocity, max_acceleration, max_jerk)
        try:
            from ruckig import InputParameter, OutputParameter, Result, Ruckig
        except ImportError as exc:
            raise ImportError("the scurve generator needs Ruckig: pip install ruckig") from exc

        self._Result = Result
        self._otg = Ruckig(dofs, self.dt)
        self._inp = InputParameter(dofs)
        self._out = OutputParameter(dofs)
        self._inp.max_velocity = self.max_velocity.tolist()
        self._inp.max_acceleration = self.max_acceleration.tolist()
        self._inp.max_jerk = self.max_jerk.tolist()

    def start(self, q_current, q_target, qd_current=None, qdd_current=None):
        zeros = [0.0] * self.dofs
        self._target = _as_array(q_target, self.dofs, "q_target")
        self._inp.current_position = _as_array(q_current, self.dofs, "q_current").tolist()
        self._inp.current_velocity = (zeros if qd_current is None else
                                      _as_array(qd_current, self.dofs, "qd_current").tolist())
        self._inp.current_acceleration = (zeros if qdd_current is None else
                                          _as_array(qdd_current, self.dofs, "qdd_current").tolist())
        self._inp.target_position = self._target.tolist()
        self._inp.target_velocity = zeros
        self._inp.target_acceleration = zeros
        self.duration = 0.0
        self._done = False

    def step(self):
        self._check_started()
        if self._done:
            return self._hold()

        result = self._otg.update(self._inp, self._out)
        if result not in (self._Result.Working, self._Result.Finished):
            raise RuntimeError(f"Ruckig failed: {result}")

        self.duration = self._out.trajectory.duration
        q = np.array(self._out.new_position)
        qd = np.array(self._out.new_velocity)
        qdd = np.array(self._out.new_acceleration)
        self._out.pass_to_input(self._inp)

        if result == self._Result.Finished:
            self._done = True
        return q, qd, qdd, self._done


_GENERATORS = {"quintic": QuinticGenerator, "scurve": SCurveGenerator}


def make_generator(kind, dofs, dt, max_velocity, max_acceleration, max_jerk):
    """kind is "quintic" or "scurve". Limits may be a scalar or one value per joint."""
    try:
        cls = _GENERATORS[kind]
    except KeyError:
        raise ValueError(f"unknown generator {kind!r}; choose from {sorted(_GENERATORS)}") from None
    return cls(dofs, dt, max_velocity, max_acceleration, max_jerk)


def rollout(gen, q_start, q_target, hold_steps=0):
    """Run a whole move offline. Returns t, q, qd, qdd arrays (one row per cycle)."""
    gen.start(q_start, q_target)
    qs, qds, qdds = [], [], []
    done = False
    while not done:
        q, qd, qdd, done = gen.step()
        qs.append(q)
        qds.append(qd) 
        qdds.append(qdd)
    for _ in range(hold_steps):
        q, qd, qdd, _ = gen.step()
        qs.append(q) 
        qds.append(qd) 
        qdds.append(qdd)
    t = gen.dt * np.arange(1, len(qs) + 1)
    return t, np.array(qs), np.array(qds), np.array(qdds)


if __name__ == "__main__":
    DOFS, DT = 3, 0.001
    LIMITS = dict(max_velocity=2.0, max_acceleration=5.0, max_jerk=50.0)
    Q_START = [0.0, 0.0, 0.0]
    Q_TARGET = [1.5, -0.8, 0.3]

    results = {}
    for kind in ("quintic", "scurve"):
        gen = make_generator(kind, DOFS, DT, **LIMITS)
        t, q, qd, qdd = rollout(gen, Q_START, Q_TARGET)
        jerk = np.diff(qdd, axis=0) / DT
        results[kind] = (t, q, qd, qdd)
        print(f"{kind:8s} duration {t[-1]:.3f} s | "
              f"peak vel {np.abs(qd).max():.3f} | "
              f"peak acc {np.abs(qdd).max():.3f} | "
              f"peak jerk {np.abs(jerk).max():.1f} | "
              f"final error {np.abs(q[-1] - Q_TARGET).max():.2e}")

    try:
        import matplotlib
        matplotlib.use("Agg")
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

