"""Centralized physical, material, fluid, and simulation parameters for NEREUS."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ManipulatorConfig:
    """Geometric and structural parameters for the two-link manipulator."""

    # Link lengths (m)
    L1: float = 0.50
    L2: float = 0.40

    # Rectangular cross-section (m)
    width: float = 0.04
    thickness: float = 0.015

    # Material properties (default: flexible engineering polymer / Delrin-like)
    # Use ~6.9e10 for Aluminum 6061, ~3.0e9 for Acetal/Delrin
    youngs_modulus: float = 3.0e9  # Pa
    rho_beam: float = 1410.0     # kg/m^3

    # Joint actuator torque limits (N*m)
    max_torque: float = 50.0

    @property
    def area(self) -> float:
        """Cross-sectional area (m^2)."""
        return self.width * self.thickness

    @property
    def moment_of_inertia(self) -> float:
        """Second moment of area about bending axis (m^4)."""
        return (self.width * (self.thickness ** 3)) / 12.0

    @property
    def mass_1(self) -> float:
        """Mass of link 1 (kg)."""
        return self.rho_beam * self.area * self.L1

    @property
    def mass_2(self) -> float:
        """Mass of link 2 (kg)."""
        return self.rho_beam * self.area * self.L2


@dataclass(frozen=True)
class FluidConfig:
    """Underwater environment parameters (seawater at ~20 C)."""

    rho_fluid: float = 1025.0    # kg/m^3
    nu_fluid: float = 1.05e-6    # kinematic viscosity (m^2/s)
    free_stream_vx: float = 0.5  # ambient current x-velocity (m/s)
    free_stream_vy: float = 0.0  # ambient current y-velocity (m^2/s)
    gravity: float = 9.81        # m/s^2


@dataclass(frozen=True)
class SimConfig:
    """Time integration and default PID control settings."""

    dt: float = 0.002            # s
    duration: float = 5.0        # s

    # Default joint-space PID gains [joint_1, joint_2]
    kp: tuple[float, float] = (45.0, 25.0)
    ki: tuple[float, float] = (8.0, 5.0)
    kd: tuple[float, float] = (10.0, 5.0)

    # Initial and target joint angles (rad)
    q_init: tuple[float, float] = (0.1, 0.2)
    q_target: tuple[float, float] = (float(np.pi / 3), float(np.pi / 4))
