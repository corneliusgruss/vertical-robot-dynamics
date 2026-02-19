"""
PD+ Controller for differential drive robot on vertical magnetic whiteboard.

This controller implements PD control with gravity and friction compensation (PD+)
for trajectory tracking. The "+" refers to the feedforward compensation terms
that cancel known gravitational and frictional effects.

Control Law:
    tau = tau_gravity + tau_friction + tau_PD

Where:
    tau_gravity: Feedforward gravity compensation (holds position against gravity)
    tau_friction: Feedforward friction compensation (overcomes Coulomb friction)
    tau_PD: Proportional-Derivative feedback for trajectory tracking

State vector: [x, y, psi, u1, u2]
    x, y: Position of center of mass (m)
    psi: Heading angle (rad)
    u1: Forward pseudo-velocity (m/s)
    u2: Rotational pseudo-velocity (rad/s)

Control inputs: [tau_L, tau_R]
    tau_L: Left wheel torque (N*m)
    tau_R: Right wheel torque (N*m)
"""

import numpy as np
from typing import Dict, Tuple, Optional
from parameters import ControllerGains


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


class PDPlusController:
    """
    PD+ (Proportional-Derivative with Gravity Compensation) Controller.

    This controller is designed for a differential drive robot operating
    on a vertical magnetic whiteboard. It combines:

    1. Gravity Compensation (Feedforward):
       - Computes torques needed to hold position against gravity
       - Based on inverse dynamics with zero velocity/acceleration

    2. PD Feedback:
       - Proportional control on position and heading errors
       - Derivative control on velocity errors
       - Errors computed in body frame for natural control

    Control Point:
        The controller tracks the wheel axle center Q, not the COM.
        - Dynamics state (x, y) represents COM position
        - Reference trajectory specifies desired Q (wheel axle) positions
        - Errors are computed by transforming COM to Q before comparison
        - Q = C + m1*e1 (wheel axle is ahead of COM by distance m1)
    """

    def __init__(self, params: Dict[str, float], gains: Optional[Dict[str, float]] = None):
        """
        Initialize PD+ controller.

        Args:
            params: Dictionary with robot parameters
                - m: Robot mass (kg)
                - I: Moment of inertia (kg*m^2)
                - R: Wheel radius (m)
                - L: Track width (m)
                - m1: Longitudinal offset COM to wheel axle (m)
                - g: Gravitational acceleration (m/s^2)
                - c_d: Friction damping coefficient (N*s/m)
            gains: Optional dictionary with controller gains
        """
        # Store parameters
        self.params = params
        self.m = params['m']
        self.I = params['I']
        self.R = params['R']
        self.L = params['L']
        self.m1 = params['m1']
        self.g = params['g']
        self.c_d = params['c_d']

        # Coulomb friction parameters (for feedforward compensation)
        self.mu = params.get('mu_coulomb', 0.0)
        self.F_n = params.get('F_normal', 0.0)
        self.r_eff = params.get('r_eff_friction', 0.1)

        # Effective rotational inertia: J = m*m1^2 + I
        self.J = self.m * self.m1**2 + self.I

        # Default gains (tuned for the WIPER robot parameters)
        # Note: J = m*m1^2 + I = 0.00127 kg*m^2 (small rotational inertia)
        # With feedforward, we use moderate feedback gains for stability
        if gains is None:
            self.gains = ControllerGains().to_dict()
        else:
            self.gains = gains

        # Torque saturation limits (from params or defaults)
        self.tau_max = params.get('tau_max', 0.5)   # N*m
        self.tau_min = params.get('tau_min', -0.5)  # N*m

    def compute_gravity_compensation(self, psi: float) -> Tuple[float, float]:
        """
        Compute torques needed to hold position against gravity.

        On a vertical surface, gravity acts in the -E2 direction (downward).
        This method computes the wheel torques needed to exactly cancel
        gravitational effects when the robot is stationary.

        From the dynamics equations (with zero velocity, solving for zero acceleration):
            du1/dt = 0 => tau_total/R - m*g*sin(psi) = 0
                      => tau_total = m * g * R * sin(psi)

            du2/dt = 0 => (tau_diff*L)/(2R) + m*g*m1*cos(psi) = 0
                      => tau_diff = -(2R/L) * m * g * m1 * cos(psi)

        Args:
            psi: Current heading angle (rad)

        Returns:
            (tau_L_g, tau_R_g): Gravity compensation torques (N*m)
        """
        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)

        # Total torque to counteract gravity component along heading
        # When heading upward (psi = pi/2), sin(psi) = 1, maximum forward torque needed
        tau_total_g = self.m * self.g * self.R * sin_psi

        # Differential torque to counteract gravitational moment from COM offset
        # The gravity term in dynamics is +m*g*m1*cos(psi), so we need NEGATIVE tau_diff
        tau_diff_g = -(2 * self.R / self.L) * self.m * self.g * self.m1 * cos_psi

        # Convert to individual wheel torques
        tau_L_g = (tau_total_g - tau_diff_g) / 2
        tau_R_g = (tau_total_g + tau_diff_g) / 2

        return tau_L_g, tau_R_g

    def compute_friction_compensation(self, u1_desired: float, u2_desired: float) -> Tuple[float, float]:
        """
        Compute torques needed to overcome Coulomb friction.

        Coulomb friction acts as a constant force opposing motion. To move in
        a desired direction, we must first overcome this friction threshold.
        This feedforward term pre-applies torque in the direction of desired motion.

        Uses smooth tanh approximation to match dynamics model:
            F_friction = μ * F_n * tanh(v / ε)

        Args:
            u1_desired: Desired forward velocity (m/s)
            u2_desired: Desired angular velocity (rad/s)

        Returns:
            (tau_L_f, tau_R_f): Friction compensation torques (N*m)
        """
        # Smoothing parameters (must match dynamics.py)
        eps_trans = 0.01  # m/s
        eps_rot = 0.05    # rad/s

        # Friction force/torque magnitudes
        F_coulomb_max = self.mu * self.F_n
        tau_coulomb_max = self.mu * self.F_n * self.r_eff

        # Smooth sign function using tanh (matches dynamics model)
        # Positive when moving in desired direction (to overcome opposing friction)
        sign_u1 = np.tanh(u1_desired / eps_trans)
        sign_u2 = np.tanh(u2_desired / eps_rot)

        # Forward torque to overcome translational friction
        # F = τ_total / R, so τ_total = F * R
        tau_total_f = F_coulomb_max * self.R * sign_u1

        # Differential torque to overcome rotational friction
        # τ_rot = τ_diff * L / (2R), so τ_diff = τ_rot * 2R / L
        tau_diff_f = tau_coulomb_max * (2 * self.R / self.L) * sign_u2

        # Convert to individual wheel torques
        tau_L_f = (tau_total_f - tau_diff_f) / 2
        tau_R_f = (tau_total_f + tau_diff_f) / 2

        return tau_L_f, tau_R_f

    def compute_errors(self, state_actual: np.ndarray,
                       state_ref: np.ndarray) -> Tuple[float, float, float, float, float]:
        """
        Compute tracking errors in body frame.

        The control point is the wheel axle center Q, not the COM.
        Reference trajectory specifies desired positions for Q.

        Args:
            state_actual: Actual robot state [x, y, psi, u1, u2] where (x,y) is COM
            state_ref: Reference state [x, y, psi, u1, u2] where (x,y) is desired Q position

        Returns:
            (e_along, e_cross, e_psi, e_u1, e_u2): Tracking errors
                e_along: Along-track position error (m) - positive = behind reference
                e_cross: Cross-track position error (m) - positive = left of path
                e_psi: Heading error (rad) - positive = need to turn CCW
                e_u1: Forward velocity error (m/s)
                e_u2: Angular velocity error (rad/s)
        """
        x_com, y_com, psi, u1, u2 = state_actual
        x_ref, y_ref, psi_ref, u1_ref, u2_ref = state_ref

        # Transform COM to wheel axle center Q (the control point)
        # Q = C + m1*e1, where e1 is the forward direction
        x_axle = x_com + self.m1 * np.cos(psi)
        y_axle = y_com + self.m1 * np.sin(psi)

        # Position errors in world frame (wheel axle vs reference)
        e_x = x_ref - x_axle
        e_y = y_ref - y_axle

        # Transform position errors to body frame
        # e_along: error along the robot's heading direction
        # e_cross: error perpendicular to heading (positive = left)
        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)

        e_along = cos_psi * e_x + sin_psi * e_y
        e_cross = -sin_psi * e_x + cos_psi * e_y

        # Heading error (wrapped to [-pi, pi])
        e_psi = wrap_angle(psi_ref - psi)

        # Velocity errors
        e_u1 = u1_ref - u1
        e_u2 = u2_ref - u2

        return e_along, e_cross, e_psi, e_u1, e_u2

    def compute_control(self, state_actual: np.ndarray,
                        state_ref: np.ndarray,
                        state_ref_next: Optional[np.ndarray] = None,
                        dt: float = 0.1) -> Tuple[float, float]:
        """
        Compute PD+ control torques.

        Combines gravity compensation and feedforward acceleration with PD feedback:
            tau = tau_gravity + tau_feedforward + tau_PD

        Args:
            state_actual: Current robot state [x, y, psi, u1, u2]
            state_ref: Reference state [x, y, psi, u1, u2]
            state_ref_next: Optional next reference state for feedforward (default: None)
            dt: Time step for computing feedforward accelerations (default: 0.1s)

        Returns:
            (tau_L, tau_R): Left and right wheel torques (N*m)
        """
        # Extract current heading for gravity compensation
        psi = state_actual[2]
        u1 = state_actual[3]
        u2 = state_actual[4]

        # Use reference velocities for feedforward
        u1_ref = state_ref[3]
        u2_ref = state_ref[4]

        # === 1. GRAVITY COMPENSATION (Feedforward) ===
        tau_L_g, tau_R_g = self.compute_gravity_compensation(psi)
        tau_total_g = tau_L_g + tau_R_g
        tau_diff_g = tau_R_g - tau_L_g

        # === 2. COMPUTE TRACKING ERRORS (needed for friction compensation direction) ===
        e_along, e_cross, e_psi, e_u1, e_u2 = self.compute_errors(state_actual, state_ref)

        # === 3. PD FEEDBACK (compute first to determine correction direction) ===
        # Forward motion (total torque): drive forward to reduce along-track error
        tau_total_pd = (self.gains['Kp_along'] * e_along +
                        self.gains['Kp_u1'] * e_u1)

        # Steering (differential torque): correct heading and cross-track errors
        tau_diff_pd = (self.gains['Kp_psi'] * e_psi +
                       self.gains['Kp_cross'] * e_cross +
                       self.gains['Kd_psi'] * e_u2)

        # === 4. FRICTION COMPENSATION (Feedforward) ===
        # Overcome Coulomb friction in direction of DESIRED motion
        tau_L_f, tau_R_f = self.compute_friction_compensation(u1_ref, u2_ref)
        tau_total_f = tau_L_f + tau_R_f

        # For rotation, compensate friction based on POSITION ERROR direction only
        # (not velocity feedback, which would cause oscillation)
        # This allows the robot to overcome stiction when correcting path errors
        position_correction = self.gains['Kp_psi'] * e_psi + self.gains['Kp_cross'] * e_cross
        u2_correction_dir = np.sign(position_correction) * 0.1 if abs(position_correction) > 0.0001 else 0
        tau_L_f_rot, tau_R_f_rot = self.compute_friction_compensation(0, u2_ref + u2_correction_dir)
        tau_diff_f = tau_R_f_rot - tau_L_f_rot

        # === 5. FEEDFORWARD ACCELERATION (if next reference provided) ===
        tau_total_ff = 0.0
        tau_diff_ff = 0.0

        if state_ref_next is not None:
            # Compute desired accelerations from reference trajectory
            du1_des = (state_ref_next[3] - state_ref[3]) / dt
            du2_des = (state_ref_next[4] - state_ref[4]) / dt

            # Invert dynamics to get feedforward torques
            # du1/dt = (1/m)[tau_total/R - c_d*u1 - m*m1*u2^2 - m*g*sin(psi)]
            # Solving for tau_total (using reference velocities):
            tau_total_ff = self.R * (
                self.m * du1_des +
                self.c_d * u1_ref +
                self.m * self.m1 * u2_ref**2
                # Note: gravity term is in tau_total_g
            )

            # du2/dt = (1/J)[(tau_diff*L)/(2*R) + m*m1*u1*u2 + m*g*m1*cos(psi)]
            # Solving for tau_diff:
            tau_diff_ff = (2 * self.R / self.L) * (
                self.J * du2_des -
                self.m * self.m1 * u1_ref * u2_ref
                # Note: gravity term is in tau_diff_g
            )

        # === 6. COMBINE FEEDFORWARD + FEEDBACK ===
        # tau = gravity + friction + acceleration_feedforward + PD_feedback
        tau_total = tau_total_g + tau_total_f + tau_total_ff + tau_total_pd
        tau_diff = tau_diff_g + tau_diff_f + tau_diff_ff + tau_diff_pd

        # === 7. CONVERT TO WHEEL TORQUES ===
        tau_L = (tau_total - tau_diff) / 2
        tau_R = (tau_total + tau_diff) / 2

        # === 8. SATURATE ===
        tau_L = np.clip(tau_L, self.tau_min, self.tau_max)
        tau_R = np.clip(tau_R, self.tau_min, self.tau_max)

        return tau_L, tau_R

    def set_gains(self, gains: Dict[str, float]) -> None:
        """Update controller gains."""
        self.gains.update(gains)

    def set_torque_limits(self, tau_min: float, tau_max: float) -> None:
        """Update torque saturation limits."""
        self.tau_min = tau_min
        self.tau_max = tau_max


if __name__ == "__main__":
    """Test the PD+ controller with simple scenarios."""
    from parameters import get_default_params

    print("=" * 60)
    print("PD+ CONTROLLER TEST")
    print("=" * 60)

    # Get default parameters
    params = get_default_params()

    # Create controller
    controller = PDPlusController(params)

    print("\nController Gains:")
    for name, value in controller.gains.items():
        print(f"  {name}: {value}")

    # Test 1: Gravity compensation at different headings
    print("\n" + "-" * 40)
    print("Test 1: Gravity Compensation")
    print("-" * 40)

    test_headings = [0, np.pi/4, np.pi/2, np.pi, -np.pi/2]
    for psi in test_headings:
        tau_L, tau_R = controller.compute_gravity_compensation(psi)
        print(f"  psi = {np.degrees(psi):6.1f}deg: tau_L = {tau_L:7.4f} N*m, tau_R = {tau_R:7.4f} N*m")

    # Test 2: PD+ control with tracking error
    print("\n" + "-" * 40)
    print("Test 2: PD+ Control with Tracking Error")
    print("-" * 40)

    # Robot at origin, reference slightly ahead and to the right
    state_actual = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # At origin, heading right
    state_ref = np.array([0.1, 0.05, 0.1, 0.1, 0.0])    # 10cm ahead, 5cm up, slight heading

    tau_L, tau_R = controller.compute_control(state_actual, state_ref)
    e_along, e_cross, e_psi, e_u1, e_u2 = controller.compute_errors(state_actual, state_ref)

    print(f"  Actual state: x={state_actual[0]:.2f}, y={state_actual[1]:.2f}, psi={np.degrees(state_actual[2]):.1f}deg")
    print(f"  Reference:    x={state_ref[0]:.2f}, y={state_ref[1]:.2f}, psi={np.degrees(state_ref[2]):.1f}deg")
    print(f"  Errors: along={e_along:.3f}m, cross={e_cross:.3f}m, psi={np.degrees(e_psi):.1f}deg")
    print(f"  Control: tau_L = {tau_L:.4f} N*m, tau_R = {tau_R:.4f} N*m")

    # Test 3: Heading upward with velocity error
    print("\n" + "-" * 40)
    print("Test 3: Heading Upward (Maximum Gravity)")
    print("-" * 40)

    state_actual = np.array([0.0, 0.5, np.pi/2, 0.0, 0.0])  # Heading up, stopped
    state_ref = np.array([0.0, 0.5, np.pi/2, 0.1, 0.0])      # Want to move up

    tau_L, tau_R = controller.compute_control(state_actual, state_ref)
    tau_L_g, tau_R_g = controller.compute_gravity_compensation(np.pi/2)

    print(f"  Heading: psi = 90deg (upward)")
    print(f"  Gravity compensation: tau_L = {tau_L_g:.4f}, tau_R = {tau_R_g:.4f} N*m")
    print(f"  Total control: tau_L = {tau_L:.4f}, tau_R = {tau_R:.4f} N*m")

    print("\n" + "=" * 60)
    print("PD+ CONTROLLER TEST COMPLETE")
    print("=" * 60)
