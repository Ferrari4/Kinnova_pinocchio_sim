import numpy as np
import quadprog
from pinocchio import (Model, Data, ReferenceFrame, updateFramePlacements, crba, nonLinearEffects,
getFrameJacobian, getFrameJacobianTimeVariation, computeJointJacobiansTimeVariation)

class lie_safety_filter:
    def __init__(self, model: Model, data: Data, tip_frame, limits, alpha_e = 0.1, cbf_gain = 1.0, 
                 r_robot=0.5, r_obs=0.5, r_min=0.0, wt=2, wr=0.5) -> None:
        
        for name, value in (("wt", wt),("wr", wr),("alpha_e", alpha_e),("cbf_gain", cbf_gain),
                            ("r_robot",r_robot),("r_obs",r_obs)):
            if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite, strictly positive scalar")
        if not np.isscalar(r_min) or not np.isfinite(r_min) or r_min < 0:
            raise ValueError("r_min must be a finite, nonnegative scalar")
            
        self.model, self.data, self.tip_frame = model, data, tip_frame
        self.cbf_gain = cbf_gain
        self.alpha_e = alpha_e
        self.v_max, self.a_max = limits
        self.W = np.diag([wt, wt, wt, wr, wr, wr])
        self.r_safe = r_robot + r_obs + r_min

    def barrier_value(self, Jb, v, h_geo):
        xi = Jb @ v
        return (self.alpha_e * h_geo) - 0.5 * xi @ self.W @ xi

    def barrier_geo(self, obstacles):
        pose = self.data.oMf[self.tip_frame]
        p = pose.translation
        R = pose.rotation
        h_geo_list, delata_list = [], []
        for obs in obstacles:
            c = obs.placement.translation.copy()
            delta = p - c
            h = delta @ delta - self.r_safe**2
            h_geo_list.append(h)
            delata_list.append(delta)

        idx = int(np.argmin(h_geo_list))
        h_geo = h_geo_list[idx]
        delta = delata_list[idx]
        obs = obstacles[idx]
        
        j_geo = np.r_[
            2.0 * R.T @ delta,
            np.zeros(3),
        ]
    
        return h_geo, j_geo, obs

    def body_kinematics(self, q, v):
        computeJointJacobiansTimeVariation(self.model, self.data, q, v)
        updateFramePlacements(self.model, self.data)

        Jb = getFrameJacobian(
            self.model, self.data, self.tip_frame,
            ReferenceFrame.LOCAL,
        ).copy()

        Jb_dot = getFrameJacobianTimeVariation(
            self.model, self.data, self.tip_frame,
            ReferenceFrame.LOCAL,
        ).copy()

        return Jb, Jb_dot

    def lie_derivatives(self, q, v, Jb, Jb_dot, j_geo):
        
        M = crba(self.model, self.data, q)
        bias_forces = nonLinearEffects(self.model, self.data, q, v)
        xi = Jb @ v
        Jb_dot_v = Jb_dot @ v
     
        Jb_Minv = np.linalg.solve(M.T, Jb.T).T

        h_geo_dot = j_geo @ xi
        energy_row = xi @ self.W

        Lf_H = (
            self.alpha_e * h_geo_dot
            - energy_row @ Jb_dot_v
            + energy_row @ Jb_Minv @ bias_forces
        )

        Lg_H = -energy_row @ Jb_Minv

        return float(Lf_H), Lg_H

    def apply_safety(self, q, v, obstacles, tau_nominal):
        Jb, Jb_dot  = self.body_kinematics(q,v)
        h_geo, j_geo, _ = self.barrier_geo(obstacles)
        H = self.barrier_value(Jb, v, h_geo)
        Lfh, Lfg = self.lie_derivatives(q, v, Jb, Jb_dot, j_geo)

        n = self.model.nv
        identity = np.eye(n)
        tau_nominal = np.asarray(tau_nominal, dtype=float)
        tau_max = np.asarray(self.model.effortLimit, dtype=float)

        # Minimize 0.5 * ||tau - tau_nominal||².
        G = identity
        a = tau_nominal

        M = crba(self.model, self.data, q).copy()
        bias_forces = nonLinearEffects(self.model, self.data, q, v).copy()

        # Joint acceleration = A @ tau + d.
        A = np.linalg.solve(M, identity)
        d = -np.linalg.solve(M, bias_forces)
        a_max = np.asarray(self.a_max, dtype=float)

        # quadprog uses C.T @ tau >= b.
        C = np.column_stack((Lfg, identity, -identity, A.T, -A.T))
        b = np.concatenate((
            [-Lfh - self.cbf_gain * H],
            -tau_max,
            -tau_max,
            -a_max - d,
            d - a_max,
        ))

        try:
            tau_safe = quadprog.solve_qp(G, a, C, b)[0]
        except ValueError as exc:
            raise RuntimeError("Safety QP failed") from exc

        self.last_diagnostics = {
            "h_geo": float(h_geo),
            "H": float(H),
            "cbf_residual": float(Lfh + Lfg @ tau_safe + self.cbf_gain * H),
        }
        return tau_safe

