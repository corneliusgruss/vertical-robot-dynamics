"""
Physical parameters for the WIPER robot dynamics simulation.

This module defines all physical constants and configuration parameters
for the differential drive robot operating on a vertical magnetic whiteboard.
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class WiperParams:
    """Physical parameters for WIPER robot dynamics."""
    
    # Robot body properties
    m: float = 0.6          # Robot mass (kg)
    I: float = 0.002        # Moment of inertia about vertical axis (kg·m²)
    
    # Wheel geometry
    R: float = 0.025        # Wheel radius (m) - 25mm = 50mm diameter
    L: float = 0.14         # Track width between wheels (m) - 150mm
    
    # Center of mass geometry
    m1: float = 0.03        # Longitudinal offset: COM to wheel axle center (m)
    m2: float = 0.0         # Lateral offset: COM to wheel axle center (m)
    
    # Environmental constants
    g: float = 9.81         # Gravitational acceleration (m/s²)
    
    # Friction/damping
    c_d: float = 0.5        # Viscous damping coefficient (N·s/m)

    # Coulomb friction (from magnetic cleaning pads)
    mu_coulomb: float = 0.35      # Kinetic friction coefficient (felt/rubber on whiteboard)
    F_normal: float = 8.0         # Total normal force from 4 magnets (~2N each through gap)
    r_eff_friction: float = 0.12  # Effective rotational friction arm (m)

    # Actuator limits (120:1 Pololu plastic gearmotor @ 6V)
    # Motor specs: 75 oz-in stall torque = 0.53 N·m, 85 RPM = 8.9 rad/s
    # Using ~70% of stall torque for safe continuous operation
    tau_max: float = 0.35   # Maximum wheel torque (N·m)
    tau_min: float = -0.35  # Minimum wheel torque (N·m)
    
    def to_dict(self) -> Dict[str, float]:
        """Convert parameters to dictionary for easy passing to functions."""
        return {
            'm': self.m,
            'I': self.I,
            'R': self.R,
            'L': self.L,
            'm1': self.m1,
            'm2': self.m2,
            'g': self.g,
            'c_d': self.c_d,
            'mu_coulomb': self.mu_coulomb,
            'F_normal': self.F_normal,
            'r_eff_friction': self.r_eff_friction,
            'tau_max': self.tau_max,
            'tau_min': self.tau_min
        }
    
    def __str__(self) -> str:
        """Pretty print parameters."""
        return (
            "WIPER Robot Parameters\n"
            "=====================\n"
            f"Mass (m):              {self.m:.3f} kg\n"
            f"Inertia (I):           {self.I:.6f} kg·m²\n"
            f"Wheel radius (R):      {self.R*1000:.1f} mm\n"
            f"Track width (L):       {self.L*1000:.1f} mm\n"
            f"COM offset fwd (m1):   {self.m1*1000:.1f} mm\n"
            f"COM offset lat (m2):   {self.m2*1000:.1f} mm\n"
            f"Gravity (g):           {self.g:.2f} m/s²\n"
            f"Viscous damping (c_d): {self.c_d:.2f} N·s/m\n"
            f"Coulomb friction (μ):  {self.mu_coulomb:.2f}\n"
            f"Normal force (F_n):    {self.F_normal:.1f} N\n"
            f"Friction arm (r_eff):  {self.r_eff_friction*1000:.1f} mm\n"
            f"Torque limits:         [{self.tau_min:.2f}, {self.tau_max:.2f}] N·m\n"
        )


@dataclass
class SimulationParams:
    """Parameters for the simulation and MPC controller."""
    dt: float = 0.01          # Time step (s)
    t_total: float = 20.0    # Total simulation duration (s)
    horizon: int = 10        # MPC prediction horizon (steps)


@dataclass
class CleaningParams:
    """Parameters for cleaning trajectory and coverage."""

    # Board dimensions (vertical whiteboard for demo)
    board_width: float = 0.9      # 90cm wide
    board_height: float = 1.2     # 120cm tall (vertical orientation)

    # Sweep parameters (robot cleans with full body width = 17.78cm)
    sweep_spacing: float = 0.19   # 19cm = robot_width - 1cm overlap
    sweep_velocity: float = 0.20  # 20 cm/s forward speed (2x faster for demo)
    turn_radius: float = 0.095    # 9.5cm = sweep_spacing/2 (lands on next sweep)
    turn_velocity_ratio: float = 0.6  # Slow down to 60% during turns

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'board_width': self.board_width,
            'board_height': self.board_height,
            'sweep_spacing': self.sweep_spacing,
            'sweep_velocity': self.sweep_velocity,
            'turn_radius': self.turn_radius,
            'turn_velocity_ratio': self.turn_velocity_ratio
        }


@dataclass
class ControllerGains:
    """PD+ controller gains (tuned for WIPER robot with Coulomb friction)."""

    # Forward motion control
    Kp_along: float = 0.6         # N·m/m - forward drive toward position
    Kp_u1: float = 0.25           # N·m/(m/s) - forward velocity tracking

    # Steering control
    Kp_psi: float = 0.12          # N·m/rad - heading tracking
    Kp_cross: float = 0.25        # N·m/m - cross-track error correction
    Kd_psi: float = 0.06          # N·m/(rad/s) - angular velocity damping (increased for stability)

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'Kp_along': self.Kp_along,
            'Kp_u1': self.Kp_u1,
            'Kp_psi': self.Kp_psi,
            'Kp_cross': self.Kp_cross,
            'Kd_psi': self.Kd_psi
        }


@dataclass
class VisualizationParams:
    """Parameters for visualization and animation."""
    # Robot dimensions
    robot_length: float = 0.108     # Visual length of robot chassis (m) 4.25 inch
    robot_width: float = 0.1778     # Visual width of robot chassis (m) 7 inch
    wheel_length: float = 0.1       # Visual length of wheels (m)
    wheel_width: float = 0.02       # Visual width of wheels (m)

    # Trajectory scaling
    trajectory_scale_x: float = 1.4  # Scale factor for Figure-8 X-axis
    trajectory_scale_y: float = 0.7  # Scale factor for Figure-8 Y-axis

    # Colors
    robot_body_color: str = '#6a6a6a'      # Light gray robot body
    robot_border_color: str = '#004790'    # Blue border/accent
    robot_arrow_color: str = '#004790'     # Blue direction arrow
    eraser_color: str = '#ffcc00'          # Yellow eraser pad
    eraser_border_color: str = '#cc9900'   # Dark yellow eraser border


def get_default_params() -> Dict[str, float]:
    """
    Get default parameters as a dictionary.
    
    Returns:
        Dictionary of parameter name -> value
    """
    params = WiperParams()
    return params.to_dict()


def get_params_object() -> WiperParams:
    """
    Get default parameters as a WiperParams object.
    
    Returns:
        WiperParams dataclass instance
    """
    return WiperParams()


def get_simulation_params() -> SimulationParams:
    """Get default simulation parameters."""
    return SimulationParams()


def get_visualization_params() -> VisualizationParams:
    """Get default visualization parameters."""
    return VisualizationParams()


def get_cleaning_params() -> CleaningParams:
    """Get default cleaning trajectory parameters."""
    return CleaningParams()


def get_controller_gains() -> ControllerGains:
    """Get default controller gains."""
    return ControllerGains()


# Additional helper functions for derived quantities
def compute_mass_matrix(params: Dict[str, float]) -> np.ndarray:
    """
    Compute the mass matrix M in pseudo-velocity coordinates.
    
    M = [[m,           0        ],
         [0,  m*m1² + I         ]]
    
    Args:
        params: Parameter dictionary
        
    Returns:
        2x2 mass matrix (numpy array)
    """
    m = params['m']
    I = params['I']
    m1 = params['m1']
    
    M = np.array([
        [m,              0.0],
        [0.0,  m * m1**2 + I]
    ])
    return M


def compute_G_matrix(psi: float, params: Dict[str, float]) -> np.ndarray:
    """
    Compute the G(q) matrix that maps pseudo-velocities to generalized velocities.
    
    q̇ = G(q) * u
    
    where u = [u1, u2]^T are pseudo-velocities (forward vel, angular vel)
    and q̇ = [ẋ, ẏ, ψ̇]^T are generalized velocities
    
    G(ψ) = [[cos(ψ),   m1*sin(ψ)],
            [sin(ψ),  -m1*cos(ψ)],
            [0,              1    ]]
    
    Args:
        psi: Heading angle (rad)
        params: Parameter dictionary
        
    Returns:
        3x2 G matrix (numpy array)
    """
    m1 = params['m1']
    
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    
    G = np.array([
        [cos_psi,   m1 * sin_psi],
        [sin_psi,  -m1 * cos_psi],
        [0.0,       1.0]
    ])
    return G


if __name__ == "__main__":
    # Print default parameters when run as script
    params_obj = get_params_object()
    print(params_obj)
    
    # Show derived quantities
    print("\nDerived Quantities:")
    print("==================")
    params_dict = params_obj.to_dict()
    M = compute_mass_matrix(params_dict)
    print(f"Mass matrix M:\n{M}\n")
    
    psi_test = np.pi / 4  # 45 degrees
    G = compute_G_matrix(psi_test, params_dict)
    print(f"G matrix at ψ={np.degrees(psi_test):.1f}°:\n{G}")