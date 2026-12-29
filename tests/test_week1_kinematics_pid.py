"""Unit tests for Week 1 two-link kinematics, dynamics, and PID controller."""

import numpy as np

from nereus.config import ManipulatorConfig, SimConfig
from nereus.control import PIDController, TwoLinkManipulator


def test_fk_ik_round_trip() -> None:
    """Inverse kinematics should recover a reachable end-effector position."""
    arm = TwoLinkManipulator(ManipulatorConfig())
    q_true = np.array([0.7, 0.9])
    _, ee = arm.forward_kinematics(q_true)
    q_ik = arm.inverse_kinematics(ee, elbow_up=False)
    _, ee_reconstructed = arm.forward_kinematics(q_ik)
    assert np.allclose(ee, ee_reconstructed, atol=1e-6)


def test_mass_matrix_symmetric_positive_definite() -> None:
    """Inertia matrix M(q) must be symmetric and positive definite."""
    arm = TwoLinkManipulator(ManipulatorConfig())
    for q2 in [-1.2, 0.0, 1.2]:
        M = arm.mass_matrix(np.array([0.4, q2]))
        assert np.allclose(M, M.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(M)
        assert np.all(eigvals > 0.0)


def test_pid_converges_to_target() -> None:
    """Baseline PID should drive the rigid 2-link arm close to q_target."""
    cfg = ManipulatorConfig()
    sim = SimConfig()
    arm = TwoLinkManipulator(cfg)
    pid = PIDController(sim.kp, sim.ki, sim.kd, max_torque=cfg.max_torque)

    q = np.array(sim.q_init, dtype=float)
    dq = np.zeros(2, dtype=float)
    q_target = np.array(sim.q_target, dtype=float)

    n_steps = int(sim.duration / sim.dt)
    for _ in range(n_steps):
        tau = pid.compute(q_target, q, sim.dt, dq_current=dq)
        q, dq = arm.step_rk4(q, dq, tau, sim.dt)

    _, ee_final = arm.forward_kinematics(q)
    _, ee_target = arm.forward_kinematics(q_target)
    assert np.linalg.norm(ee_final - ee_target) < 0.01
