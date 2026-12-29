"""Week 1 Demo: Two-link rigid underwater manipulator with baseline PID control."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is on sys.path when running as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nereus.config import FluidConfig, ManipulatorConfig, SimConfig
from nereus.control import PIDController, TwoLinkManipulator, compute_step_metrics


def run_demo() -> None:
    """Simulate a 5-second step response and save summary plots."""
    manip_cfg = ManipulatorConfig()
    fluid_cfg = FluidConfig()
    sim_cfg = SimConfig()

    arm = TwoLinkManipulator(manip_cfg, fluid_cfg, include_gravity=True, include_buoyancy=True)
    pid = PIDController(
        kp=sim_cfg.kp,
        ki=sim_cfg.ki,
        kd=sim_cfg.kd,
        max_torque=manip_cfg.max_torque,
    )

    n_steps = int(sim_cfg.duration / sim_cfg.dt)
    time = np.arange(n_steps) * sim_cfg.dt

    q = np.array(sim_cfg.q_init, dtype=float)
    dq = np.zeros(2, dtype=float)
    q_target = np.array(sim_cfg.q_target, dtype=float)
    _, ee_target = arm.forward_kinematics(q_target)

    q_hist = np.zeros((n_steps, 2))
    tau_hist = np.zeros((n_steps, 2))
    ee_hist = np.zeros((n_steps, 2))
    elbow_hist = np.zeros((n_steps, 2))

    for i in range(n_steps):
        elbow, ee = arm.forward_kinematics(q)
        q_hist[i] = q
        elbow_hist[i] = elbow
        ee_hist[i] = ee

        tau = pid.compute(q_target=q_target, q_current=q, dt=sim_cfg.dt, dq_current=dq)
        tau_hist[i] = tau
        q, dq = arm.step_rk4(q, dq, tau, sim_cfg.dt)

    metrics = compute_step_metrics(time, ee_hist, ee_target)
    print("Week 1 Rigid 2-Link PID Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.6f}")

    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("NEREUS Week 1: Rigid 2-Link Underwater Manipulator (Baseline PID)", fontsize=13)

    # 1. Joint angles
    ax = axes[0, 0]
    ax.plot(time, np.rad2deg(q_hist[:, 0]), label="q1 (deg)")
    ax.plot(time, np.rad2deg(q_hist[:, 1]), label="q2 (deg)")
    ax.axhline(np.rad2deg(q_target[0]), color="C0", linestyle="--", alpha=0.6, label="q1 target")
    ax.axhline(np.rad2deg(q_target[1]), color="C1", linestyle="--", alpha=0.6, label="q2 target")
    ax.set_title("Joint Angles")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. End-effector tracking error
    ax = axes[0, 1]
    ee_err = np.linalg.norm(ee_hist - ee_target[None, :], axis=1)
    ax.plot(time, ee_err * 1000.0, color="crimson")
    ax.set_title("End-Effector Positioning Error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (mm)")
    ax.grid(True, alpha=0.3)

    # 3. Control torques
    ax = axes[1, 0]
    ax.plot(time, tau_hist[:, 0], label="tau1 (N·m)")
    ax.plot(time, tau_hist[:, 1], label="tau2 (N·m)")
    ax.set_title("Joint Control Torques")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (N·m)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Workspace trajectory & final pose
    ax = axes[1, 1]
    ax.plot(ee_hist[:, 0], ee_hist[:, 1], "b-", alpha=0.7, label="EE path")
    ax.plot(ee_target[0], ee_target[1], "r*", markersize=12, label="Target")
    # Initial pose
    ax.plot([0, elbow_hist[0, 0], ee_hist[0, 0]], [0, elbow_hist[0, 1], ee_hist[0, 1]], "k--", alpha=0.5, label="Initial pose")
    # Final pose
    ax.plot([0, elbow_hist[-1, 0], ee_hist[-1, 0]], [0, elbow_hist[-1, 1], ee_hist[-1, 1]], "g-o", linewidth=2, label="Final pose")
    ax.set_title("2D Workspace Trajectory")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "week1_rigid_pid.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    run_demo()
