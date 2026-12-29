"""Planar two-link robotic manipulator kinematics and rigid-body dynamics."""

import numpy as np

from nereus.config import FluidConfig, ManipulatorConfig


class TwoLinkManipulator:
    """Rigid-body kinematics and Euler-Lagrange dynamics for a planar 2-link arm.

    Link 1 rotates about the base origin (0, 0) by angle q1 (from +x axis).
    Link 2 rotates relative to Link 1 by angle q2.
    """

    def __init__(
        self,
        config: ManipulatorConfig | None = None,
        fluid: FluidConfig | None = None,
        include_gravity: bool = True,
        include_buoyancy: bool = True,
    ) -> None:
        self.cfg = config or ManipulatorConfig()
        self.fluid = fluid or FluidConfig()
        self.include_gravity = include_gravity
        self.include_buoyancy = include_buoyancy

        self.L1 = self.cfg.L1
        self.L2 = self.cfg.L2
        self.m1 = self.cfg.mass_1
        self.m2 = self.cfg.mass_2

        # Center of mass at link midpoints
        self.lc1 = 0.5 * self.L1
        self.lc2 = 0.5 * self.L2

        # Moments of inertia about each link's center of mass (slender rod)
        self.I1 = (1.0 / 12.0) * self.m1 * (self.L1 ** 2)
        self.I2 = (1.0 / 12.0) * self.m2 * (self.L2 ** 2)

    @property
    def effective_gravity(self) -> float:
        """Net downward acceleration accounting for buoyancy when submerged."""
        if not self.include_gravity:
            return 0.0
        if not self.include_buoyancy:
            return self.fluid.gravity
        # Effective weight factor: (rho_beam - rho_fluid) / rho_beam
        buoyancy_factor = (self.cfg.rho_beam - self.fluid.rho_fluid) / self.cfg.rho_beam
        return self.fluid.gravity * buoyancy_factor

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute (elbow_pos, end_effector_pos) in 2D Cartesian coordinates."""
        q1, q2 = float(q[0]), float(q[1])
        x1 = self.L1 * np.cos(q1)
        y1 = self.L1 * np.sin(q1)
        x2 = x1 + self.L2 * np.cos(q1 + q2)
        y2 = y1 + self.L2 * np.sin(q1 + q2)
        return np.array([x1, y1]), np.array([x2, y2])

    def inverse_kinematics(self, target_xy: np.ndarray, elbow_up: bool = False) -> np.ndarray:
        """Analytical inverse kinematics for a reachable 2D target (x, y)."""
        x, y = float(target_xy[0]), float(target_xy[1])
        r2 = x * x + y * y
        cos_q2 = (r2 - self.L1 ** 2 - self.L2 ** 2) / (2.0 * self.L1 * self.L2)
        cos_q2 = float(np.clip(cos_q2, -1.0, 1.0))

        sin_q2 = np.sqrt(max(0.0, 1.0 - cos_q2 ** 2))
        if elbow_up:
            sin_q2 = -sin_q2

        q2 = np.arctan2(sin_q2, cos_q2)
        k1 = self.L1 + self.L2 * cos_q2
        k2 = self.L2 * sin_q2
        q1 = np.arctan2(y, x) - np.arctan2(k2, k1)
        return np.array([q1, q2], dtype=float)

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Compute the 2x2 planar end-effector Jacobian J(q)."""
        q1, q2 = float(q[0]), float(q[1])
        s1 = np.sin(q1)
        c1 = np.cos(q1)
        s12 = np.sin(q1 + q2)
        c12 = np.cos(q1 + q2)
        return np.array(
            [
                [-self.L1 * s1 - self.L2 * s12, -self.L2 * s12],
                [self.L1 * c1 + self.L2 * c12, self.L2 * c12],
            ],
            dtype=float,
        )

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute the 2x2 symmetric positive-definite inertia matrix M(q)."""
        c2 = np.cos(float(q[1]))
        m11 = (
            self.m1 * (self.lc1 ** 2)
            + self.I1
            + self.m2 * (self.L1 ** 2 + self.lc2 ** 2 + 2.0 * self.L1 * self.lc2 * c2)
            + self.I2
        )
        m12 = self.m2 * (self.lc2 ** 2 + self.L1 * self.lc2 * c2) + self.I2
        m22 = self.m2 * (self.lc2 ** 2) + self.I2
        return np.array([[m11, m12], [m12, m22]], dtype=float)

    def coriolis_matrix(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Compute the 2x2 Coriolis and centrifugal matrix C(q, dq)."""
        h = -self.m2 * self.L1 * self.lc2 * np.sin(float(q[1]))
        dq1, dq2 = float(dq[0]), float(dq[1])
        return np.array(
            [
                [h * dq2, h * (dq1 + dq2)],
                [-h * dq1, 0.0],
            ],
            dtype=float,
        )

    def gravity_vector(self, q: np.ndarray) -> np.ndarray:
        """Compute the 2x1 gravity/buoyancy restoring torque vector G(q)."""
        g_eff = self.effective_gravity
        if g_eff == 0.0:
            return np.zeros(2, dtype=float)
        q1, q2 = float(q[0]), float(q[1])
        g1 = (self.m1 * self.lc1 + self.m2 * self.L1) * g_eff * np.cos(q1) + (
            self.m2 * self.lc2 * g_eff * np.cos(q1 + q2)
        )
        g2 = self.m2 * self.lc2 * g_eff * np.cos(q1 + q2)
        return np.array([g1, g2], dtype=float)

    def acceleration(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        tau_ext: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve M(q) ddq = tau - tau_ext - C(q, dq) dq - G(q)."""
        ext = np.zeros(2, dtype=float) if tau_ext is None else np.asarray(tau_ext, dtype=float)
        M = self.mass_matrix(q)
        C = self.coriolis_matrix(q, dq)
        G = self.gravity_vector(q)
        rhs = np.asarray(tau, dtype=float) - ext - C @ dq - G
        return np.linalg.solve(M, rhs)

    def step_rk4(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        dt: float,
        tau_ext: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance manipulator state (q, dq) by dt using 4th-order Runge-Kutta."""
        k1_q = dq
        k1_dq = self.acceleration(q, dq, tau, tau_ext)

        k2_q = dq + 0.5 * dt * k1_dq
        k2_dq = self.acceleration(q + 0.5 * dt * k1_q, k2_q, tau, tau_ext)

        k3_q = dq + 0.5 * dt * k2_dq
        k3_dq = self.acceleration(q + 0.5 * dt * k2_q, k3_q, tau, tau_ext)

        k4_q = dq + dt * k3_dq
        k4_dq = self.acceleration(q + dt * k3_q, k4_q, tau, tau_ext)

        q_next = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        dq_next = dq + (dt / 6.0) * (k1_dq + 2.0 * k2_dq + 2.0 * k3_dq + k4_dq)
        return q_next, dq_next
