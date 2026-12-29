"""Joint-space PID controller and step-response evaluation metrics."""

import numpy as np


class PIDController:
    """Multi-joint PID controller with anti-windup and torque saturation."""

    def __init__(
        self,
        kp: np.ndarray | tuple[float, ...],
        ki: np.ndarray | tuple[float, ...],
        kd: np.ndarray | tuple[float, ...],
        max_torque: float = 50.0,
        integral_limit: float = 10.0,
    ) -> None:
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.max_torque = float(max_torque)
        self.integral_limit = float(integral_limit)

        self._integral = np.zeros_like(self.kp)
        self._prev_error = np.zeros_like(self.kp)
        self._initialized = False

    def reset(self) -> None:
        """Reset controller internal integrator and derivative state."""
        self._integral.fill(0.0)
        self._prev_error.fill(0.0)
        self._initialized = False

    def compute(
        self,
        q_target: np.ndarray,
        q_current: np.ndarray,
        dt: float,
        dq_current: np.ndarray | None = None,
        feedforward: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute saturated joint torques."""
        error = np.asarray(q_target, dtype=float) - np.asarray(q_current, dtype=float)

        self._integral += error * dt
        self._integral = np.clip(self._integral, -self.integral_limit, self.integral_limit)

        if dq_current is not None:
            # Derivative on measurement avoids derivative kick on target step changes
            d_term = -self.kd * np.asarray(dq_current, dtype=float)
        elif self._initialized and dt > 0.0:
            d_term = self.kd * ((error - self._prev_error) / dt)
        else:
            d_term = np.zeros_like(error)

        self._prev_error = error.copy()
        self._initialized = True

        tau = self.kp * error + self.ki * self._integral + d_term
        if feedforward is not None:
            tau = tau + np.asarray(feedforward, dtype=float)

        return np.clip(tau, -self.max_torque, self.max_torque)


def compute_step_metrics(
    time: np.ndarray,
    ee_positions: np.ndarray,
    ee_target: np.ndarray,
    tol_fraction: float = 0.02,
) -> dict[str, float]:
    """Compute end-effector tracking metrics for a step-response trajectory.

    Returns:
        Dictionary with final_error_m, max_error_m, rmse_m, and settling_time_s.
    """
    errors = np.linalg.norm(ee_positions - ee_target[None, :], axis=1)
    initial_error = max(float(errors[0]), 1e-9)
    threshold = tol_fraction * initial_error

    # Last index where error exceeded the settling threshold
    outside = np.where(errors > threshold)[0]
    if len(outside) == 0:
        settling_time = float(time[0])
    elif outside[-1] == len(time) - 1:
        settling_time = float("inf")
    else:
        settling_time = float(time[outside[-1] + 1])

    return {
        "final_error_m": float(errors[-1]),
        "max_error_m": float(np.max(errors)),
        "rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "settling_time_s": settling_time,
    }
