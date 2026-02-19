"""
Script to generate figures for the IEEE dynamics modelling report.

Generates 4 figures:
1. Problem Setup (Schematic)
2. Work-Energy Verification (Active Figure-8)
3. Trajectory Tracking (Performance)
4. Control Performance (Error & Torques)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Arc
from scipy.integrate import solve_ivp, cumulative_trapezoid
import time

# Import project modules
from dynamics import wiper_dynamics, compute_energy, pseudo_velocities_to_wheel_velocities
from parameters import get_default_params, get_simulation_params, get_visualization_params
from pd_plus_controller import PDPlusController
from test_pd_plus import generate_figure8_trajectory

def setup_plot_style():
    """Set up matplotlib style for IEEE papers."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.titlesize': 12,
        'lines.linewidth': 1.5,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--'
    })

def generate_problem_setup_figure(params):
    """
    Figure 1: Problem setup diagram.
    Shows robot on whiteboard with coordinate frames, gravity vector, and offsets m1, m2.
    """
    print("Generating Figure 1: Problem Setup...")
    
    vis_params = get_visualization_params()
    
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Whiteboard area
    ax.set_xlim(-0.1, 0.7)
    ax.set_ylim(-0.1, 0.7)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # --- Inertial Frame {I} ---
    origin = (0, 0)
    ax.arrow(origin[0], origin[1], 0.4, 0, head_width=0.03, head_length=0.07, fc='k', ec='k')
    ax.arrow(origin[0], origin[1], 0, 0.4, head_width=0.03, head_length=0.07, fc='k', ec='k')
    ax.text(0.5, 0, '$E_1$', fontsize=12)
    ax.text(0, 0.5, '$E_2$', fontsize=12)
    ax.text(-0.05, -0.05, '$\{I\}$', fontsize=14, fontweight='bold')
    
    # --- Robot State ---
    rx, ry = 0.25, 0.3  # Wheel Axle Center Position
    psi = np.radians(30)
    
    # Robot Dimensions from parameters
    # Note: params['L'] is track width. vis_params has body dimensions.
    # We use visual dimensions for the body rectangle.
    L_body = vis_params.robot_length
    W_body = vis_params.robot_width
    
    # Rotation Matrix
    c, s = np.cos(psi), np.sin(psi)
    R = np.array([[c, -s], [s, c]])
    
    # --- Body Frame {B} at Wheel Axle Center ---
    # x_b points forward, y_b points left
    # Scale axes to be slightly larger than robot body
    xb_len = L_body / 2 + 0.1
    yb_len = W_body / 2 + 0.1
    
    xb_end = np.array([rx, ry]) + R @ np.array([xb_len, 0])
    yb_end = np.array([rx, ry]) + R @ np.array([0, yb_len])
    
    ax.arrow(rx, ry, xb_end[0]-rx, xb_end[1]-ry, head_width=0.02, head_length=0.04, fc='r', ec='r')
    ax.arrow(rx, ry, yb_end[0]-rx, yb_end[1]-ry, head_width=0.02, head_length=0.04, fc='g', ec='g')
    
    ax.text(xb_end[0] + 0.04, xb_end[1], '$e_1$', color='r', fontsize=12)
    ax.text(yb_end[0] + 0.01, yb_end[1] + 0.02, '$e_2$', color='g', fontsize=12)
    
    # --- Robot Body Outline ---
    # Centered at Axle (rx, ry) as requested
    
    # COM is at (m1, m2) in Body Frame
    m1 = params['m1']
    m2 = params['m2']
    
    com_body = np.array([m1, m2])
    com_global = np.array([rx, ry]) + R @ com_body
    
    # Draw Rectangle centered at Axle
    # Corners relative to Axle
    corners_body = np.array([
        [-L_body/2, -W_body/2],
        [L_body/2, -W_body/2],
        [L_body/2, W_body/2],
        [-L_body/2, W_body/2]
    ])
    corners_global = (R @ corners_body.T).T + np.array([rx, ry])
    
    rect = plt.Polygon(corners_global, closed=True, facecolor='lightblue', edgecolor='blue', alpha=0.3)
    ax.add_patch(rect)
    
    # --- Wheels ---
    # Track width L is distance between wheel centers
    track_width = params['L']
    wheel_len = vis_params.wheel_length
    wheel_width = vis_params.wheel_width
    
    # Left Wheel (at y = +L/2)
    # Right Wheel (at y = -L/2)
    for y_offset in [track_width/2, -track_width/2]:
        # Wheel center in body frame
        wc_body = np.array([0, y_offset])
        
        # Wheel corners relative to wheel center
        w_corners_rel = np.array([
            [-wheel_len/2, -wheel_width/2],
            [wheel_len/2, -wheel_width/2],
            [wheel_len/2, wheel_width/2],
            [-wheel_len/2, wheel_width/2]
        ])
        
        # Wheel corners in body frame
        w_corners_body = w_corners_rel + wc_body
        
        # Transform to global
        w_corners_global = (R @ w_corners_body.T).T + np.array([rx, ry])
        
        w_rect = plt.Polygon(w_corners_global, closed=True, facecolor='black', edgecolor='black', alpha=0.8)
        ax.add_patch(w_rect)
    
    # --- Points of Interest ---
    # Axle Center (Q)
    ax.plot(rx, ry, 'ko', markersize=4)  
    ax.text(rx - 0.02, ry-0.04, '$Q$', fontsize=12)

    # COM (C)
    ax.plot(com_global[0], com_global[1], 'ko', markersize=4)
    ax.text(com_global[0]-0.02, com_global[1]+ 0.01, '$C$', fontsize=12)
    
    # --- Offsets m1, m2 ---
    # Draw lines indicating m1 and m2
    # Project COM onto x_b axis
    proj_x = np.array([rx, ry]) + R @ np.array([m1, 0])
    
    # Line along x_b from Axle to projection
    ax.plot([rx, proj_x[0]], [ry, proj_x[1]], 'k--', linewidth=1)
    # Label m1
    # If m1 is small, putting text might be crowded. 
    # We'll try to place it reasonably.
    ax.text((rx+proj_x[0])/2, (ry+proj_x[1])/2 - 0.03, '$m_1$', fontsize=11, color='k')
    
    # Line from projection to COM (m2)
    ax.plot([proj_x[0], com_global[0]], [proj_x[1], com_global[1]], 'k--', linewidth=1)
    # Label m2
    if abs(m2) > 1e-3:
        ax.text((proj_x[0]+com_global[0])/2 - 0.05, (proj_x[1]+com_global[1])/2 + 0.05, '$m_2$', fontsize=11, color='k')
    
    # --- Gravity ---
    gx, gy = 0.58, 0.65
    ax.arrow(gx, gy, 0, -0.1, head_width=0.03, head_length=0.06, fc='black', ec='black', width=0.002)
    ax.text(gx+0.05, gy-0.07, '$\mathbf{g}$', color='black', fontsize=14)
    
    # --- Friction Force ---
    # Opposing x_b (assuming forward motion)
    # Start at Q (rx, ry)
    f_len = 0.1
    f_end = np.array([rx, ry]) - R @ np.array([f_len, 0])
    
    ax.arrow(rx, ry, f_end[0]-rx, f_end[1]-ry, head_width=0.03, head_length=0.06, fc='orange', ec='orange', width=0.002)
    ax.text(f_end[0] - 0.05, f_end[1] + 0.05, '$\mathbf{F}_f$', color='orange', fontsize=14)
    
    # --- Heading Angle (psi) ---
    # Draw horizontal dashed line from Axle
    ax.plot([rx, rx + 0.3], [ry, ry], 'k--', linewidth=1, alpha=0.6)
    
    # Draw Arc
    # Arc centered at (rx, ry), width/height 0.3, angle 0, theta1 0, theta2 psi (degrees)
    psi_deg = np.degrees(psi)
    arc = Arc((rx, ry), 0.3, 0.3, angle=0, theta1=0, theta2=psi_deg, color='k', linewidth=1)
    ax.add_patch(arc)
    
    # Label psi
    # Position at half angle, slightly outside arc
    label_r = 0.2
    label_angle = psi / 2
    lx = rx + label_r * np.cos(label_angle)
    ly = ry + label_r * np.sin(label_angle)
    ax.text(lx - 0.08, ly - 0.03, '$\psi$', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('docs/dynamics_modelling/figures/figure1_problem_setup.png', dpi=300)
    plt.close()

def run_active_simulation():
    """Run active simulation with PD+ controller."""
    print("Running Active Simulation (Trajectory Tracking)...")
    
    params = get_default_params()
    sim_params = get_simulation_params()
    vis_params = get_visualization_params()
    
    dt = sim_params.dt
    t_total = sim_params.t_total
    
    controller = PDPlusController(params)
    
    t_ref, ref_traj = generate_figure8_trajectory(
        t_total, dt,
        scale_x=vis_params.trajectory_scale_x,
        scale_y=vis_params.trajectory_scale_y
    )
    
    state = ref_traj[0].copy()
    
    history_state = [state.copy()]
    history_control = []
    history_time = [0.0]
    
    for i in range(len(t_ref) - 1):
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]
        
        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)
        
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt), state, method='RK45'
        )
        state = sol.y[:, -1]
        
        history_state.append(state.copy())
        history_control.append([tau_L, tau_R])
        history_time.append(t_ref[i] + dt)
        
    return np.array(history_time), np.array(history_state), np.array(history_control), ref_traj, params

def generate_work_energy_figure(t, states, controls, params):
    """
    Figure 2: Work-Energy Verification.
    Validates that Delta(E_mech) = W_motor - W_diss.
    """
    print("Generating Figure 2: Work-Energy Verification...")
    
    # 1. Compute Mechanical Energy (E_mech)
    E_mech = []
    for s in states:
        _, _, e = compute_energy(s, params)
        E_mech.append(e)
    E_mech = np.array(E_mech)
    
    # 2. Compute Power and Work
    # Need to match time steps. controls has length N-1, states has N
    # We'll compute power at each step i and integrate
    
    P_motor = []
    P_diss = []
    
    c_d = params['c_d']
    
    for i in range(len(controls)):
        # State at start of interval
        s = states[i]
        u1 = s[3]
        u2 = s[4]
        
        # Controls
        tau_L, tau_R = controls[i]
        
        # Wheel velocities
        omega_L, omega_R = pseudo_velocities_to_wheel_velocities(u1, u2, params)
        
        # Motor Power (Input)
        p_in = tau_L * omega_L + tau_R * omega_R
        P_motor.append(p_in)
        
        # Dissipated Power (Friction)
        p_out = c_d * u1**2
        P_diss.append(p_out)
        
    P_motor = np.array(P_motor)
    P_diss = np.array(P_diss)
    
    # Integrate to get Work
    # Use trapezoidal rule or simple dt sum
    dt = np.diff(t)
    
    # Simple integration
    W_motor = np.concatenate(([0], np.cumsum(P_motor * dt)))
    W_diss = np.concatenate(([0], np.cumsum(P_diss * dt)))
    
    # 3. Energy Balance Check
    # E_sys = E_mech - W_motor + W_diss
    # Should be constant (equal to E_mech[0])
    E_sys = E_mech - W_motor + W_diss
    
    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Plot Mechanical Energy (shows dynamics)
    ax.plot(t, E_mech, 'b-', label='Mechanical ($E_{mech}$)', alpha=0.6)
    
    # Plot System Energy (Conservation Check)
    ax.plot(t, E_sys, 'k-', linewidth=2, label='Total System ($E_{sys}$)')
    
    # Reference line
    ax.axhline(y=E_mech[0], color='r', linestyle=':', alpha=0.5)
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Energy (J)')
    ax.legend(loc='center right')
    
    # Drift
    drift = np.max(np.abs(E_sys - E_mech[0]))
    ax.text(0.02, 0.95, f'Max Drift: {drift:.2e} J', transform=ax.transAxes, 
            verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('docs/dynamics_modelling/figures/figure2_energy_conservation.png', dpi=300)
    plt.close()

def generate_trajectory_figure(actual_traj, ref_traj, params):
    """
    Figure 3: Trajectory tracking.
    The x-y plane figure-8.
    """
    print("Generating Figure 3: Trajectory Tracking...")
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Transform to wheel axle for plotting (what we track)
    m1 = params['m1']
    
    # Actual
    psi = actual_traj[:, 2]
    x_axle = actual_traj[:, 0] + m1 * np.cos(psi)
    y_axle = actual_traj[:, 1] + m1 * np.sin(psi)
    
    # Plot
    ax.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', linewidth=1.5, label='Reference')
    ax.plot(x_axle, y_axle, 'b-', linewidth=2, alpha=0.7, label='Actual')
    
    # Start/End markers
    ax.plot(x_axle[0], y_axle[0], 'go', markersize=8, label='Start')
    ax.plot(x_axle[-1], y_axle[-1], 'rs', markersize=8, label='End')
    
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.axis('equal')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('docs/dynamics_modelling/figures/figure3_trajectory_tracking.png', dpi=300)
    plt.close()

def generate_performance_figure(t, actual_traj, ref_traj, controls, params):
    """
    Figure 4: Control performance.
    Subplots: Tracking Error and Wheel Torques.
    """
    print("Generating Figure 4: Control Performance...")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    
    # 1. Tracking Error
    m1 = params['m1']
    psi = actual_traj[:, 2]
    x_axle = actual_traj[:, 0] + m1 * np.cos(psi)
    y_axle = actual_traj[:, 1] + m1 * np.sin(psi)
    axle_pos = np.column_stack([x_axle, y_axle])
    
    n = min(len(axle_pos), len(ref_traj))
    error = np.linalg.norm(axle_pos[:n] - ref_traj[:n, :2], axis=1) * 100 # cm
    
    ax1.plot(t[:n], error, 'k-', linewidth=1.5)
    ax1.axhline(y=5.0, color='r', linestyle='--', label='5cm Limit')
    ax1.set_ylabel('Tracking Error (cm)')
    ax1.legend(loc='upper right')
    ax1.set_ylim(0, max(10, np.max(error)*1.1))
    
    # 2. Torques
    # Pad controls
    ctrl_padded = np.vstack([controls, controls[-1]])
    ax2.step(t, ctrl_padded[:, 0], 'b-', label='$\tau_L$')
    ax2.step(t, ctrl_padded[:, 1], 'r-', label='$\tau_R$')
    
    # Limits
    tau_max = params['tau_max']
    ax2.axhline(y=tau_max, color='k', linestyle=':', alpha=0.5, label='Saturation')
    ax2.axhline(y=-tau_max, color='k', linestyle=':', alpha=0.5)
    
    ax2.set_ylabel('Torque (N$\cdot$m)')
    ax2.set_xlabel('Time (s)')
    ax2.legend(loc='upper right', ncol=3)
    ax2.set_ylim(-tau_max*1.2, tau_max*1.2)
    
    plt.tight_layout()
    plt.savefig('docs/dynamics_modelling/figures/figure4_control_performance.png', dpi=300)
    plt.close()

def main():
    setup_plot_style()
    
    # Run Active Simulation (used for all other figures)
    t_active, actual_traj, controls, ref_traj, params = run_active_simulation()

    # 1. Problem Setup
    generate_problem_setup_figure(params)
    
    # 2. Work-Energy Verification (Active)
    generate_work_energy_figure(t_active, actual_traj, controls, params)
    
    # 3. Trajectory Tracking
    generate_trajectory_figure(actual_traj, ref_traj, params)
    
    # 4. Control Performance
    generate_performance_figure(t_active, actual_traj, ref_traj, controls, params)
    
    print("\nAll figures generated successfully in docs/dynamics_modelling/figures/:")
    print(" - figure1_problem_setup.png")
    print(" - figure2_energy_conservation.png")
    print(" - figure3_trajectory_tracking.png")
    print(" - figure4_control_performance.png")

if __name__ == "__main__":
    main()
