"""
Test script for cleaning trajectory simulation.

Runs the PD+ controller on a boustrophedon cleaning trajectory and
generates figures for the EK505 report.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time

from dynamics import wiper_dynamics, compute_energy
from parameters import get_default_params, get_cleaning_params
from pd_plus_controller import PDPlusController
from cleaning_trajectory import generate_cleaning_trajectory, compute_coverage_metrics


def run_cleaning_simulation():
    """Run the cleaning trajectory simulation."""
    print("=" * 60)
    print("CLEANING TRAJECTORY SIMULATION")
    print("=" * 60)

    # Setup
    params = get_default_params()
    cleaning_params = get_cleaning_params()
    dt = 0.01  # Match trajectory generator timestep

    # Create controller
    controller = PDPlusController(params)

    # Generate cleaning trajectory - use centralized CleaningParams
    board_width = cleaning_params.board_width
    board_height = cleaning_params.board_height
    sweep_spacing = cleaning_params.sweep_spacing

    print(f"\nBoard dimensions: {board_width*100:.0f} x {board_height*100:.0f} cm")
    print(f"Sweep spacing: {sweep_spacing*100:.0f} cm")

    t_ref, ref_traj = generate_cleaning_trajectory(
        board_width=board_width,
        board_height=board_height
    )

    print(f"Trajectory duration: {t_ref[-1]:.1f} s")
    print(f"Trajectory points: {len(t_ref)}")

    # Initial state (start at reference)
    state = ref_traj[0].copy()

    print(f"\nController Gains:")
    for name, value in controller.gains.items():
        print(f"  {name}: {value}")

    print("\nStarting simulation...")
    start_time = time.time()

    # Storage
    history_state = [state.copy()]
    history_control = []
    history_time = [0.0]
    history_energy = []

    # Compute initial energy
    T, U, E = compute_energy(state, params)
    history_energy.append({'T': T, 'U': U, 'E': E})

    # Simulation loop
    for i in range(len(t_ref) - 1):
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]

        # Compute control
        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)

        # Simulate one step
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt), state, method='RK45'
        )
        state = sol.y[:, -1]

        # Store
        history_state.append(state.copy())
        history_control.append([tau_L, tau_R])
        history_time.append(t_ref[i] + dt)

        # Energy
        T, U, E = compute_energy(state, params)
        history_energy.append({'T': T, 'U': U, 'E': E})

        if i % 500 == 0:
            print(f"  Step {i}/{len(t_ref)}: t={t_ref[i]:.1f}s")

    elapsed = time.time() - start_time
    print(f"\nSimulation complete in {elapsed:.2f}s")

    # Convert to arrays
    states = np.array(history_state)
    controls = np.array(history_control)
    t = np.array(history_time)

    # Transform to wheel axle position
    m1 = params['m1']
    psi = states[:, 2]
    x_axle = states[:, 0] + m1 * np.cos(psi)
    y_axle = states[:, 1] + m1 * np.sin(psi)

    # Calculate metrics
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    # Position errors (after initial convergence)
    start_idx = int(1.0 / dt)
    n = min(len(states), len(ref_traj))
    axle_pos = np.column_stack([x_axle, y_axle])

    if n > start_idx:
        errors = np.linalg.norm(axle_pos[start_idx:n] - ref_traj[start_idx:n, :2], axis=1)
        max_error = np.max(errors) * 100  # cm
        mean_error = np.mean(errors) * 100
        rms_error = np.sqrt(np.mean(errors**2)) * 100
    else:
        max_error = mean_error = rms_error = 0

    print(f"\nTracking Performance:")
    print(f"  Max Error: {max_error:.2f} cm")
    print(f"  Mean Error: {mean_error:.2f} cm")
    print(f"  RMS Error: {rms_error:.2f} cm")

    # Coverage metrics
    coverage = compute_coverage_metrics(
        np.column_stack([x_axle, y_axle, psi, states[:, 3], states[:, 4]]),
        board_width, board_height
    )
    print(f"\nCoverage Metrics:")
    print(f"  Coverage: {coverage['coverage_percent']:.1f}%")
    print(f"  Path Length: {coverage['path_length']:.2f} m")
    print(f"  Board Area: {coverage['board_area']*10000:.0f} cm²")

    # Control effort
    torque_L = controls[:, 0]
    torque_R = controls[:, 1]
    print(f"\nControl Effort:")
    print(f"  Max |τ_L|: {np.max(np.abs(torque_L)):.3f} N·m")
    print(f"  Max |τ_R|: {np.max(np.abs(torque_R)):.3f} N·m")
    print(f"  RMS τ_L: {np.sqrt(np.mean(torque_L**2)):.3f} N·m")
    print(f"  RMS τ_R: {np.sqrt(np.mean(torque_R**2)):.3f} N·m")

    # Energy
    E_array = np.array([e['E'] for e in history_energy])
    print(f"\nEnergy:")
    print(f"  Initial: {E_array[0]:.4f} J")
    print(f"  Final: {E_array[-1]:.4f} J")
    print(f"  Max: {np.max(E_array):.4f} J")

    # Time to clean
    cleaning_time = t_ref[-1]
    cleaning_rate = coverage['board_area'] / cleaning_time * 10000 * 60  # cm²/min
    print(f"\nEfficiency:")
    print(f"  Time to Clean: {cleaning_time:.1f} s")
    print(f"  Cleaning Rate: {cleaning_rate:.0f} cm²/min")

    # Check success
    print("\n" + "-" * 40)
    if max_error < 5:
        print("[PASS] Max tracking error < 5 cm")
    else:
        print(f"[WARN] Max tracking error {max_error:.1f} cm > 5 cm")

    if coverage['coverage_percent'] > 95:
        print("[PASS] Coverage > 95%")
    else:
        print(f"[WARN] Coverage {coverage['coverage_percent']:.1f}% < 95%")

    # Generate figures
    generate_figures(t, states, controls, ref_traj, t_ref, params,
                     board_width, board_height, coverage)

    return {
        'max_error_cm': max_error,
        'mean_error_cm': mean_error,
        'rms_error_cm': rms_error,
        'coverage_percent': coverage['coverage_percent'],
        'path_length_m': coverage['path_length'],
        'cleaning_time_s': cleaning_time,
        'max_torque_Nm': max(np.max(np.abs(torque_L)), np.max(np.abs(torque_R))),
        'rms_torque_Nm': np.sqrt((np.mean(torque_L**2) + np.mean(torque_R**2)) / 2)
    }


def generate_figures(t, states, controls, ref_traj, t_ref, params,
                     board_width, board_height, coverage):
    """Generate figures for the report."""

    m1 = params['m1']
    psi = states[:, 2]
    x_axle = states[:, 0] + m1 * np.cos(psi)
    y_axle = states[:, 1] + m1 * np.sin(psi)

    # Figure 1: Cleaning Trajectory Tracking
    fig1, ax1 = plt.subplots(figsize=(8, 6))

    # Board outline
    bw, bh = board_width, board_height
    ax1.fill([-bw/2, bw/2, bw/2, -bw/2, -bw/2],
             [-bh/2, -bh/2, bh/2, bh/2, -bh/2],
             color='whitesmoke', edgecolor='gray', linewidth=2)

    # Reference and actual trajectory
    ax1.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', linewidth=1, alpha=0.5, label='Reference')
    ax1.plot(x_axle, y_axle, 'b-', linewidth=1.5, label='Actual')
    ax1.plot(x_axle[0], y_axle[0], 'go', markersize=10, label='Start', zorder=5)
    ax1.plot(x_axle[-1], y_axle[-1], 'rs', markersize=10, label='End', zorder=5)

    ax1.set_xlabel('X Position (m)', fontsize=11)
    ax1.set_ylabel('Y Position (m)', fontsize=11)
    ax1.set_title(f'Cleaning Trajectory Tracking\nCoverage: {coverage["coverage_percent"]:.1f}%', fontsize=12)
    ax1.set_aspect('equal')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('docs/intro_robotics/cleaning_trajectory_tracking.png', dpi=300)
    print("\nSaved: docs/intro_robotics/cleaning_trajectory_tracking.png")

    # Figure 2: Control Performance (4 subplots)
    fig2, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Tracking error
    ax = axes[0, 0]
    n = min(len(states), len(ref_traj))
    axle_pos = np.column_stack([x_axle[:n], y_axle[:n]])
    error = np.linalg.norm(axle_pos - ref_traj[:n, :2], axis=1) * 100
    ax.plot(t[:n], error, 'r-', linewidth=1)
    ax.axhline(y=5, color='g', linestyle='--', label='5 cm limit')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Tracking Error (cm)')
    ax.set_title('Position Tracking Error')
    ax.set_ylim(0, max(10, np.max(error) * 1.1))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Wheel torques
    ax = axes[0, 1]
    controls_padded = np.vstack([controls, controls[-1]])
    ax.plot(t, controls_padded[:, 0], 'b-', linewidth=1, label='τ_L')
    ax.plot(t, controls_padded[:, 1], 'r-', linewidth=1, label='τ_R')
    tau_max = params['tau_max']
    ax.axhline(y=tau_max, color='k', linestyle=':', alpha=0.5)
    ax.axhline(y=-tau_max, color='k', linestyle=':', alpha=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Torque (N·m)')
    ax.set_title('Wheel Torques')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Velocities
    ax = axes[1, 0]
    ax.plot(t, states[:, 3], 'b-', linewidth=1, label='u₁ (forward)')
    ax.plot(t, states[:, 4], 'r-', linewidth=1, label='u₂ (angular)')
    ax.plot(t_ref, ref_traj[:, 3], 'b--', alpha=0.4)
    ax.plot(t_ref, ref_traj[:, 4], 'r--', alpha=0.4)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity')
    ax.set_title('Pseudo-velocities (solid=actual, dashed=reference)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Y position (altitude) vs time
    ax = axes[1, 1]
    ax.plot(t, y_axle, 'b-', linewidth=1.5)
    ax.fill_between(t, -board_height/2, y_axle, alpha=0.2)
    ax.axhline(y=board_height/2, color='k', linestyle='--', alpha=0.5, label='Board top')
    ax.axhline(y=-board_height/2, color='k', linestyle='--', alpha=0.5, label='Board bottom')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title('Vertical Progress (Altitude)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('docs/intro_robotics/cleaning_control_performance.png', dpi=300)
    print("Saved: docs/intro_robotics/cleaning_control_performance.png")

    plt.close('all')


if __name__ == "__main__":
    # Create output directory if needed
    import os
    os.makedirs('docs/intro_robotics', exist_ok=True)

    # Run simulation
    metrics = run_cleaning_simulation()

    print("\n" + "=" * 60)
    print("SUMMARY METRICS (for report)")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"  {key}: {value:.2f}")
