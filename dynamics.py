"""
Dynamics model for differential drive robot on vertical magnetic whiteboard.

This module implements the equations of motion derived using Lagrangian
mechanics with nonholonomic constraints.

State vector: [x, y, ψ, u₁, u₂]
    x, y: Position of center of mass (m)
    ψ: Heading angle (rad)
    u₁: Forward pseudo-velocity (m/s)
    u₂: Rotational pseudo-velocity (rad/s)

Control inputs: [τ_L, τ_R]
    τ_L: Left wheel torque (N·m)
    τ_R: Right wheel torque (N·m)
"""

import numpy as np
from typing import Dict, Tuple


def wiper_dynamics(t: float, 
                   state: np.ndarray, 
                   tau_L: float, 
                   tau_R: float, 
                   params: Dict[str, float]) -> np.ndarray:
    """
    Compute state derivatives for differential drive robot on vertical surface.

    Implements the coupled ODEs:
    1. du₁/dt = (1/m) * [F_forward - viscous - coulomb - centrifugal - gravity_tan]
    2. du₂/dt = (1/J) * [Torque_diff + τ_coulomb + Coriolis + gravity_moment]
    3. dx/dt = cos(ψ) * u₁ + m₁*sin(ψ) * u₂
    4. dy/dt = sin(ψ) * u₁ - m₁*cos(ψ) * u₂
    5. dψ/dt = u₂

    where J = m*m₁² + I (effective rotational inertia)

    Friction model includes:
    - Viscous damping: F = -c_d * u₁ (proportional to velocity)
    - Coulomb friction: F = -μ * F_normal * sign(u₁) (constant magnitude)
    - Rotational friction: τ = -μ * F_normal * r_eff * sign(u₂)

    Args:
        t: Current time (s) - required by scipy integrators
        state: State vector [x, y, psi, u1, u2]
        tau_L: Left wheel torque (N·m)
        tau_R: Right wheel torque (N·m)
        params: Dictionary of physical parameters including:
            - mu_coulomb: Kinetic friction coefficient (default 0)
            - F_normal: Total normal force from magnets (N, default 0)
            - r_eff_friction: Effective rotational friction arm (m)

    Returns:
        d_state: Time derivative [dx/dt, dy/dt, dpsi/dt, du1/dt, du2/dt]
    """
    # Extract state components
    x, y, psi, u1, u2 = state
    
    # Extract parameters
    m = params['m']       # Robot mass (kg)
    I = params['I']       # Moment of inertia (kg·m²)
    R = params['R']       # Wheel radius (m)
    L = params['L']       # Track width (m)
    m1 = params['m1']     # Longitudinal offset COM to wheel axle (m)
    m2 = params['m2']     # Lateral offset (m)
    g = params['g']       # Gravity (m/s²)
    c_d = params['c_d']   # Viscous damping coefficient (N·s/m)

    # Coulomb friction parameters (with defaults for backward compatibility)
    mu = params.get('mu_coulomb', 0.0)        # Kinetic friction coefficient
    F_n = params.get('F_normal', 0.0)         # Total normal force from magnets (N)
    r_eff = params.get('r_eff_friction', 0.1) # Effective rotational friction arm (m)
    
    # Compute trigonometric functions (used multiple times)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    
    # ============================================
    # KINEMATIC EQUATIONS (from G(q) matrix)
    # ============================================
    # q̇ = G(q) * u
    # where G(q) is the constraint matrix
    
    dx_dt = cos_psi * u1 + m1 * sin_psi * u2
    dy_dt = sin_psi * u1 - m1 * cos_psi * u2
    dpsi_dt = u2
    
    # ============================================
    # DYNAMIC EQUATIONS
    # ============================================
    # M(q) * u̇ = G^T * Q - m(q, u)
    # where M is the mass matrix in pseudo-velocity coords
    # Q are generalized forces
    # m(q,u) contains Coriolis and conservative force terms

    # --- Compute control forces ---
    # Total torque (creates forward thrust)
    tau_total = tau_L + tau_R
    # Differential torque (creates rotation)
    tau_diff = tau_R - tau_L

    # Convert wheel torques to forces/moments
    # Forward force component: F_forward = tau_total / R
    # Differential moment: M_diff = tau_diff * L / (2*R)

    # --- Coulomb friction (kinetic) ---
    # From magnetic cleaning pads pressing against whiteboard
    # F_coulomb = -μ * F_normal * sign(velocity)
    # τ_coulomb = -μ * F_normal * r_effective * sign(angular_velocity)
    #
    # Use smooth tanh approximation to avoid discontinuity at zero velocity
    # that causes ODE solver to take infinitely small steps.
    # tanh(v/ε) ≈ sign(v) for |v| >> ε, smooth transition near zero
    eps_trans = 0.01   # Smoothing parameter for translational velocity (m/s)
    eps_rot = 0.05     # Smoothing parameter for angular velocity (rad/s)

    F_coulomb = -mu * F_n * np.tanh(u1 / eps_trans)
    tau_coulomb = -mu * F_n * r_eff * np.tanh(u2 / eps_rot)

    # --- Forward acceleration equation (du1/dt) ---
    # m * du1/dt = tau_total/R - c_d*u1 + F_coulomb - m*m1*u2² - m*g*sin(ψ)
    #
    # Terms:
    # 1. tau_total/R: Total forward thrust from wheels
    # 2. -c_d*u1: Viscous damping (opposes motion, proportional to velocity)
    # 3. F_coulomb: Coulomb friction (opposes motion, constant magnitude)
    # 4. -m*m1*u2²: Centrifugal-like effect from rotation
    # 5. -m*g*sin(ψ): Gravitational component opposing upward motion

    du1_dt = (1.0 / m) * (
        tau_total / R           # Forward thrust
        - c_d * u1              # Viscous damping
        + F_coulomb             # Coulomb friction (already negative when opposing)
        - m * m1 * u2**2        # Centrifugal effect
        - m * g * sin_psi       # Gravity tangential component
    )

    # --- Rotational acceleration equation (du2/dt) ---
    # J * du2/dt = (tau_diff * L)/(2*R) + tau_coulomb + m*m1*u1*u2 + m*g*m1*cos(ψ)
    # where J = m*m1² + I (effective rotational inertia)
    #
    # Terms:
    # 1. (tau_diff * L)/(2*R): Differential torque creates rotation
    # 2. tau_coulomb: Coulomb friction torque from pads (opposes rotation)
    # 3. m*m1*u1*u2: Coriolis-like coupling term
    # 4. +m*g*m1*cos(ψ): Gravitational moment (tail-heavy configuration)

    J = m * m1**2 + I  # Effective rotational inertia

    du2_dt = (1.0 / J) * (
        (tau_diff * L) / (2.0 * R)  # Differential thrust moment
        + tau_coulomb                # Coulomb friction torque (already signed)
        + m * m1 * u1 * u2           # Coriolis coupling
        + m * g * m1 * cos_psi       # Gravitational moment
    )
    
    # Return state derivative vector
    d_state = np.array([dx_dt, dy_dt, dpsi_dt, du1_dt, du2_dt])
    
    return d_state


def compute_energy(state: np.ndarray, params: Dict[str, float]) -> Tuple[float, float, float]:
    """
    Compute total mechanical energy of the system.
    
    E = T + U
    where:
    T = (1/2) * m * (u1² + (m1*u2)²) + (1/2) * I * u2²  (kinetic)
    U = m * g * y  (potential)
    
    Note: In pseudo-velocity coordinates, the kinetic energy simplifies.
    The mass matrix M is diagonal: M = [[m, 0], [0, m*m1² + I]]
    So: T = (1/2) * u^T * M * u = (1/2)*m*u1² + (1/2)*(m*m1² + I)*u2²
    
    Args:
        state: State vector [x, y, psi, u1, u2]
        params: Dictionary of physical parameters
        
    Returns:
        (T, U, E): Kinetic energy, potential energy, total energy (all in Joules)
    """
    x, y, psi, u1, u2 = state
    
    m = params['m']
    I = params['I']
    m1 = params['m1']
    g = params['g']
    
    # Kinetic energy (in pseudo-velocity coordinates)
    T_trans = 0.5 * m * u1**2
    T_rot = 0.5 * (m * m1**2 + I) * u2**2
    T = T_trans + T_rot
    
    # Potential energy (gravitational, on vertical surface)
    U = m * g * y
    
    # Total energy
    E = T + U
    
    return T, U, E


def wheel_velocities_to_torques(omega_L_des: float, 
                                 omega_R_des: float,
                                 omega_L_actual: float,
                                 omega_R_actual: float,
                                 K_servo: float = 0.1) -> Tuple[float, float]:
    """
    Simple servo model: converts desired wheel velocities to torques.
    
    This is a placeholder for more realistic servo dynamics.
    For now, implements simple proportional control:
    τ = K * (ω_desired - ω_actual)
    
    Args:
        omega_L_des: Desired left wheel angular velocity (rad/s)
        omega_R_des: Desired right wheel angular velocity (rad/s)
        omega_L_actual: Actual left wheel angular velocity (rad/s)
        omega_R_actual: Actual right wheel angular velocity (rad/s)
        K_servo: Servo proportional gain (N·m/(rad/s))
        
    Returns:
        (tau_L, tau_R): Left and right wheel torques (N·m)
    """
    tau_L = K_servo * (omega_L_des - omega_L_actual)
    tau_R = K_servo * (omega_R_des - omega_R_actual)
    
    return tau_L, tau_R


def pseudo_velocities_to_wheel_velocities(u1: float, 
                                          u2: float, 
                                          params: Dict[str, float]) -> Tuple[float, float]:
    """
    Convert pseudo-velocities to wheel angular velocities.
    
    Kinematic relationships:
    u1 = R * (ω_L + ω_R) / 2  (forward velocity)
    u2 = R * (ω_R - ω_L) / L  (rotational velocity)
    
    Solving for wheel velocities:
    ω_L = u1/R - u2*L/(2*R)
    ω_R = u1/R + u2*L/(2*R)
    
    Args:
        u1: Forward pseudo-velocity (m/s)
        u2: Rotational pseudo-velocity (rad/s)
        params: Dictionary of physical parameters
        
    Returns:
        (omega_L, omega_R): Left and right wheel angular velocities (rad/s)
    """
    R = params['R']
    L = params['L']
    
    omega_L = u1 / R - u2 * L / (2.0 * R)
    omega_R = u1 / R + u2 * L / (2.0 * R)
    
    return omega_L, omega_R


if __name__ == "__main__":
    """Test the dynamics function with simple inputs."""
    from parameters import get_default_params
    
    print("Testing WIPER dynamics module\n")
    print("=" * 50)
    
    # Get default parameters
    params = get_default_params()
    
    # Test state: robot at origin, heading right, with some velocity
    state = np.array([0.0, 0.5, 0.0, 0.1, 0.0])
    print(f"Test state: {state}")
    print(f"  Position: ({state[0]:.2f}, {state[1]:.2f}) m")
    print(f"  Heading: {np.degrees(state[2]):.1f}°")
    print(f"  Forward velocity: {state[3]:.2f} m/s")
    print(f"  Angular velocity: {state[4]:.2f} rad/s\n")
    
    # Test with no torques
    t = 0.0
    tau_L = 0.0
    tau_R = 0.0
    
    d_state = wiper_dynamics(t, state, tau_L, tau_R, params)
    
    print(f"State derivatives (no torques):")
    print(f"  dx/dt = {d_state[0]:.4f} m/s")
    print(f"  dy/dt = {d_state[1]:.4f} m/s")
    print(f"  dψ/dt = {d_state[2]:.4f} rad/s")
    print(f"  du1/dt = {d_state[3]:.4f} m/s²")
    print(f"  du2/dt = {d_state[4]:.4f} rad/s²\n")
    
    # Compute energy
    T, U, E = compute_energy(state, params)
    print(f"Energy:")
    print(f"  Kinetic (T) = {T:.6f} J")
    print(f"  Potential (U) = {U:.6f} J")
    print(f"  Total (E) = {E:.6f} J\n")
    
    print("=" * 50)
    print("Dynamics module test complete!")