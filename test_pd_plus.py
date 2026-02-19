"""
Test script for PD+ controller on WIPER robot.

This script simulates the whiteboard-cleaning robot following a Figure-8
trajectory using the PD+ (PD with gravity compensation) controller.

The script:
1. Generates a smooth Figure-8 reference trajectory
2. Simulates the closed-loop system with the PD+ controller
3. Plots the results showing tracking performance
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from dynamics import wiper_dynamics
from parameters import get_default_params, get_simulation_params, get_visualization_params
from pd_plus_controller import PDPlusController
import time


def generate_figure8_trajectory(t_total, dt, scale_x=1.0, scale_y=0.5, period=None):
    """
    Generate a Figure-8 (Lemniscate) trajectory.

    This creates a smooth, dynamically feasible trajectory with analytically
    computed velocities and angular velocities.

    Args:
        t_total: Total trajectory time (s)
        dt: Time step (s)
        scale_x: Scale factor for Y-axis (vertical extent)
        scale_y: Scale factor for X-axis (horizontal extent)
        period: Period for one complete figure-8 (default: t_total)
    """
    t = np.arange(0, t_total, dt)

    # Parameters for figure 8 (Lissajous curve)
    # Period T = t_total by default (complete one figure-8 in the given time)
    T = period if period is not None else t_total
    omega = 2 * np.pi / T

    # Rotated 90 degrees CCW: x' = -y, y' = x
    x = -scale_y * np.sin(2 * omega * t)
    y = scale_x * np.sin(omega * t)

    # Derivatives for velocity and heading
    vx = -scale_y * 2 * omega * np.cos(2 * omega * t)
    vy = scale_x * omega * np.cos(omega * t)

    # Heading
    psi = np.arctan2(vy, vx)

    # Linear velocity (forward speed)
    v_lin = np.sqrt(vx**2 + vy**2)

    # Angular velocity (dpsi/dt) computed analytically
    # dpsi/dt = (vx*ay - vy*ax) / (vx^2 + vy^2)
    ax = scale_y * (2 * omega)**2 * np.sin(2 * omega * t)
    ay = -scale_x * omega**2 * np.sin(omega * t)
    omega_rot = (vx * ay - vy * ax) / (vx**2 + vy**2)

    # Unwrap psi to avoid jumps
    psi = np.unwrap(psi)

    # State: [x, y, psi, u1, u2] where u1=forward velocity, u2=angular velocity
    trajectory = np.column_stack([x, y, psi, v_lin, omega_rot])

    return t, trajectory


def run_pd_plus_test():
    """Run the PD+ controller test."""
    print("=" * 60)
    print("PD+ CONTROLLER VERIFICATION")
    print("=" * 60)

    # 1. Setup
    params = get_default_params()
    sim_params = get_simulation_params()
    vis_params = get_visualization_params()

    dt = 0.01  # Use same timestep as cleaning test for stability
    t_total = sim_params.t_total

    # Create PD+ Controller
    controller = PDPlusController(params)

    # Generate Reference Trajectory (Figure-8 pattern)
    # Trajectory is generated directly for the desired robot position (no COM shift needed)
    t_ref, ref_traj = generate_figure8_trajectory(
        t_total, dt,
        scale_x=vis_params.trajectory_scale_x,
        scale_y=vis_params.trajectory_scale_y
    )

    # Initial State (start at reference trajectory)
    state = ref_traj[0].copy()

    print(f"\nSimulation Parameters:")
    print(f"  Duration: {t_total}s")
    print(f"  Time Step: {dt}s")
    print(f"  Trajectory points: {len(t_ref)}")

    print(f"\nController Gains:")
    for name, value in controller.gains.items():
        print(f"  {name}: {value}")

    print("\nStarting simulation...")

    # Storage
    history_state = [state.copy()]
    history_control = []
    history_time = [0.0]

    start_time = time.time()

    # 2. Simulation Loop
    for i in range(len(t_ref) - 1):
        current_t = t_ref[i]

        # Get current and next reference states for feedforward
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]

        # Compute PD+ control with feedforward
        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)

        # Apply Control (Simulate 1 step using RK45)
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt),
            state,
            method='RK45'
        )
        state = sol.y[:, -1]

        # Store
        history_state.append(state.copy())
        history_control.append([tau_L, tau_R])
        history_time.append(current_t + dt)

        if i % 50 == 0:
            print(f"  Step {i}/{len(t_ref)}: t={current_t:.1f}s")

    elapsed = time.time() - start_time
    print(f"\nSimulation complete in {elapsed:.2f}s")

    # Convert to arrays
    history_state = np.array(history_state)
    history_control = np.array(history_control)
    history_time = np.array(history_time)

    # Transform COM to wheel axle position for error calculation
    # COM is BEHIND wheel axle (tail-heavy), so axle = COM + m1*e1
    m1 = params['m1']
    psi = history_state[:, 2]
    x_axle = history_state[:, 0] + m1 * np.cos(psi)
    y_axle = history_state[:, 1] + m1 * np.sin(psi)
    axle_pos = np.column_stack([x_axle, y_axle])

    # Calculate metrics (wheel axle position vs reference)
    final_error = np.linalg.norm(axle_pos[-1] - ref_traj[-1, :2])

    # Calculate errors (ignoring first 2 seconds for convergence)
    start_idx = int(2.0 / dt)
    n = min(len(axle_pos), len(ref_traj))
    if n > start_idx:
        position_errors = np.linalg.norm(axle_pos[start_idx:n] - ref_traj[start_idx:n, :2], axis=1)
        max_error = np.max(position_errors)
        mean_error = np.mean(position_errors)
        rms_error = np.sqrt(np.mean(position_errors**2))
    else:
        max_error = mean_error = rms_error = 0.0

    print(f"\n" + "-" * 40)
    print("RESULTS")
    print("-" * 40)
    print(f"Final Position Error: {final_error:.4f} m")
    print(f"Max Position Error (after 2s): {max_error:.4f} m")
    print(f"Mean Position Error (after 2s): {mean_error:.4f} m")
    print(f"RMS Position Error (after 2s): {rms_error:.4f} m")
    print(f"Final State: [{', '.join(f'{x:.3f}' for x in history_state[-1])}]")

    # Check success criteria
    if max_error < 0.05:
        print("\n[PASS] Position error < 5cm")
    else:
        print(f"\n[WARN] Position error {max_error*100:.1f}cm > 5cm target")

    # 3. Visualization
    plot_results(history_time, history_state, history_control, ref_traj, t_ref, params)


def plot_results(t, states, controls, ref_traj, t_ref, params=None):
    """Plot simulation results."""
    fig = plt.figure(figsize=(15, 10))

    # Transform COM position to wheel axle position Q for plotting
    # COM is BEHIND wheel axle (tail-heavy), so axle = COM + m1*e1
    m1 = params['m1'] if params else 0.03
    psi = states[:, 2]
    x_axle = states[:, 0] + m1 * np.cos(psi)
    y_axle = states[:, 1] + m1 * np.sin(psi)

    # 1. Trajectory (X-Y) - Plot wheel axle position, not COM
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', alpha=0.5, label='Reference')
    ax1.plot(x_axle, y_axle, 'b-', linewidth=1.5, label='Wheel Axle Path')
    ax1.plot(x_axle[0], y_axle[0], 'go', markersize=10, label='Start')
    ax1.plot(x_axle[-1], y_axle[-1], 'ro', markersize=10, label='End')
    ax1.set_title('Trajectory Tracking (Figure-8 Pattern)')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.8, 1.8)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')

    # 2. Position vs Time (wheel axle position)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(t, x_axle, 'b-', label='x (actual)')
    ax2.plot(t, y_axle, 'r-', label='y (actual)')
    ax2.plot(t_ref, ref_traj[:, 0], 'b--', alpha=0.4, label='x (ref)')
    ax2.plot(t_ref, ref_traj[:, 1], 'r--', alpha=0.4, label='y (ref)')
    ax2.set_title('Wheel Axle Position vs Time')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position (m)')
    ax2.set_ylim(-1.8, 1.8)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')

    # 3. Controls
    ax3 = plt.subplot(2, 2, 3)
    # Pad controls to match time length
    controls_padded = np.vstack([controls, controls[-1]])
    ax3.step(t, controls_padded[:, 0], 'b-', label='tau_L', where='post')
    ax3.step(t, controls_padded[:, 1], 'r-', label='tau_R', where='post')
    ax3.axhline(y=0.5, color='k', linestyle=':', alpha=0.5, label='Saturation')
    ax3.axhline(y=-0.5, color='k', linestyle=':', alpha=0.5)
    ax3.set_title('Control Inputs (Wheel Torques)')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Torque (N*m)')
    ax3.set_ylim(-0.6, 0.6)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper right')

    # 4. Position Tracking Error
    ax4 = plt.subplot(2, 2, 4)
    n = min(len(states), len(ref_traj))
    error = np.linalg.norm(states[:n, :2] - ref_traj[:n, :2], axis=1)
    ax4.plot(t[:n], error * 100, 'r-')  # Convert to cm
    ax4.axhline(y=5, color='g', linestyle='--', alpha=0.7, label='5cm target')
    ax4.set_title('Position Tracking Error')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Error (cm)')
    ax4.set_ylim(0, 15)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('pd_plus_verification.png', dpi=150)
    print(f"\nPlot saved: pd_plus_verification.png")


if __name__ == "__main__":
    run_pd_plus_test()
