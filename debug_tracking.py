"""
Diagnostic script to debug trajectory tracking issues.
Specifically investigates why the robot doesn't return to the path after turns.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from dynamics import wiper_dynamics
from parameters import get_default_params, get_visualization_params, get_cleaning_params
from pd_plus_controller import PDPlusController, wrap_angle
from cleaning_trajectory import generate_cleaning_trajectory


def run_diagnostic():
    """Run simulation and collect detailed tracking diagnostics."""

    print("=" * 60)
    print("TRAJECTORY TRACKING DIAGNOSTIC")
    print("=" * 60)

    # Setup
    params = get_default_params()
    cleaning_params = get_cleaning_params()
    dt = 0.01

    # Generate trajectory
    t_ref, ref_traj = generate_cleaning_trajectory(
        board_width=cleaning_params.board_width,
        board_height=cleaning_params.board_height,
        sweep_spacing=cleaning_params.sweep_spacing,
        sweep_velocity=cleaning_params.sweep_velocity,
        turn_radius=cleaning_params.turn_radius
    )

    # Run simulation and collect errors
    controller = PDPlusController(params)
    m1 = params['m1']
    state = ref_traj[0].copy()

    # Storage for diagnostics
    times = []
    states = []
    refs = []
    errors_along = []
    errors_cross = []
    errors_psi = []
    errors_u1 = []
    errors_u2 = []
    tau_Ls = []
    tau_Rs = []

    print("\nRunning simulation with error logging...")

    for i in range(len(t_ref) - 1):
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]

        # Compute control (this also computes errors internally)
        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)

        # Manually compute errors for logging
        e_along, e_cross, e_psi, e_u1, e_u2 = controller.compute_errors(state, ref_state)

        # Log everything
        times.append(i * dt)
        states.append(state.copy())
        refs.append(ref_state.copy())
        errors_along.append(e_along)
        errors_cross.append(e_cross)
        errors_psi.append(e_psi)
        errors_u1.append(e_u1)
        errors_u2.append(e_u2)
        tau_Ls.append(tau_L)
        tau_Rs.append(tau_R)

        # Integrate dynamics
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt), state, method='RK45'
        )
        state = sol.y[:, -1]

    # Convert to arrays
    times = np.array(times)
    states = np.array(states)
    refs = np.array(refs)
    errors_along = np.array(errors_along)
    errors_cross = np.array(errors_cross)
    errors_psi = np.array(errors_psi)
    errors_u1 = np.array(errors_u1)
    errors_u2 = np.array(errors_u2)
    tau_Ls = np.array(tau_Ls)
    tau_Rs = np.array(tau_Rs)

    # Compute actual wheel axle positions
    psi_all = states[:, 2]
    x_axle = states[:, 0] + m1 * np.cos(psi_all)
    y_axle = states[:, 1] + m1 * np.sin(psi_all)

    # Find turn transitions (where u2_ref changes from non-zero to zero)
    u2_ref = refs[:, 4]
    turn_ends = []
    for i in range(1, len(u2_ref)):
        if abs(u2_ref[i-1]) > 0.1 and abs(u2_ref[i]) < 0.05:
            turn_ends.append(i)

    print(f"\nFound {len(turn_ends)} turn transitions")

    # Analyze the first turn in detail
    if turn_ends:
        first_turn = turn_ends[0]
        window = 200  # +/- 2 seconds around turn
        start_idx = max(0, first_turn - window)
        end_idx = min(len(times), first_turn + window)

        print(f"\n{'='*60}")
        print(f"DETAILED ANALYSIS: First Turn (around t={times[first_turn]:.2f}s)")
        print(f"{'='*60}")

        # Print state at key moments
        for offset, label in [(-50, "Before turn end"), (0, "Turn end"),
                               (50, "50 steps after"), (100, "100 steps after"),
                               (200, "200 steps after")]:
            idx = first_turn + offset
            if 0 <= idx < len(times):
                print(f"\n{label} (t={times[idx]:.2f}s):")
                print(f"  Actual:    x={x_axle[idx]:.4f}, y={y_axle[idx]:.4f}, psi={np.degrees(states[idx,2]):.2f}°")
                print(f"  Reference: x={refs[idx,0]:.4f}, y={refs[idx,1]:.4f}, psi={np.degrees(refs[idx,2]):.2f}°")
                print(f"  Errors:    e_along={errors_along[idx]*100:.2f}cm, e_cross={errors_cross[idx]*100:.2f}cm, e_psi={np.degrees(errors_psi[idx]):.2f}°")
                print(f"  Velocity:  u1={states[idx,3]:.3f}, u1_ref={refs[idx,3]:.3f}")
                print(f"  Control:   tau_L={tau_Ls[idx]:.4f}, tau_R={tau_Rs[idx]:.4f}, diff={tau_Rs[idx]-tau_Ls[idx]:.4f}")

    # Create diagnostic plots
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))

    # Plot 1: Trajectory comparison (zoomed on first turn)
    ax = axes[0, 0]
    if turn_ends:
        first_turn = turn_ends[0]
        window = 300
        start_idx = max(0, first_turn - window)
        end_idx = min(len(times), first_turn + window)

        ax.plot(refs[start_idx:end_idx, 0], refs[start_idx:end_idx, 1],
                'b--', linewidth=2, label='Reference', alpha=0.7)
        ax.plot(x_axle[start_idx:end_idx], y_axle[start_idx:end_idx],
                'r-', linewidth=2, label='Actual')

        # Mark turn end
        ax.plot(refs[first_turn, 0], refs[first_turn, 1], 'go', markersize=10, label='Turn end (ref)')
        ax.plot(x_axle[first_turn], y_axle[first_turn], 'mo', markersize=10, label='Turn end (actual)')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f'First Turn Region (t={times[first_turn]:.1f}s)')
        ax.legend()
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    # Plot 2: Full trajectory
    ax = axes[0, 1]
    ax.plot(refs[:, 0], refs[:, 1], 'b--', linewidth=1, label='Reference', alpha=0.5)
    ax.plot(x_axle, y_axle, 'r-', linewidth=1, label='Actual', alpha=0.7)
    for i, te in enumerate(turn_ends[:5]):
        ax.plot(refs[te, 0], refs[te, 1], 'go', markersize=6)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Full Trajectory')
    ax.legend()
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # Plot 3: Position errors over time
    ax = axes[1, 0]
    ax.plot(times, errors_along * 100, 'b-', label='Along-track (cm)')
    ax.plot(times, errors_cross * 100, 'r-', label='Cross-track (cm)')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    for te in turn_ends[:5]:
        ax.axvline(x=times[te], color='g', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (cm)')
    ax.set_title('Position Errors (green = turn ends)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Heading error
    ax = axes[1, 1]
    ax.plot(times, np.degrees(errors_psi), 'g-', label='Heading error')
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    for te in turn_ends[:5]:
        ax.axvline(x=times[te], color='r', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Error (deg)')
    ax.set_title('Heading Error (red = turn ends)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 5: Actual vs Reference heading
    ax = axes[2, 0]
    ax.plot(times, np.degrees(states[:, 2]), 'r-', label='Actual psi', alpha=0.7)
    ax.plot(times, np.degrees(refs[:, 2]), 'b--', label='Reference psi', alpha=0.7)
    for te in turn_ends[:5]:
        ax.axvline(x=times[te], color='g', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Heading (deg)')
    ax.set_title('Heading: Actual vs Reference')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 6: Control torques
    ax = axes[2, 1]
    ax.plot(times, tau_Ls, 'b-', label='tau_L', alpha=0.7)
    ax.plot(times, tau_Rs, 'r-', label='tau_R', alpha=0.7)
    ax.plot(times, tau_Rs - tau_Ls, 'g-', label='tau_diff', alpha=0.7)
    for te in turn_ends[:5]:
        ax.axvline(x=times[te], color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Torque (N·m)')
    ax.set_title('Control Torques')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 7: Reference u2 (angular velocity) - to show turn regions
    ax = axes[3, 0]
    ax.plot(times, refs[:, 4], 'b-', label='u2_ref (rad/s)')
    ax.plot(times, states[:, 4], 'r-', label='u2_actual (rad/s)', alpha=0.7)
    for te in turn_ends[:5]:
        ax.axvline(x=times[te], color='g', linestyle='--', alpha=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angular velocity (rad/s)')
    ax.set_title('Angular Velocity (turn detection)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 8: Error decomposition after first turn
    ax = axes[3, 1]
    if turn_ends:
        first_turn = turn_ends[0]
        window = 300
        start_idx = first_turn
        end_idx = min(len(times), first_turn + window)

        t_window = times[start_idx:end_idx] - times[start_idx]

        # Compute what each error term contributes to tau_diff
        Kp_psi = controller.gains['Kp_psi']
        Kp_cross = controller.gains['Kp_cross']
        Kd_psi = controller.gains['Kd_psi']

        contrib_psi = Kp_psi * errors_psi[start_idx:end_idx]
        contrib_cross = Kp_cross * errors_cross[start_idx:end_idx]
        contrib_u2 = Kd_psi * errors_u2[start_idx:end_idx]

        ax.plot(t_window, contrib_psi * 1000, 'g-', label=f'Kp_psi*e_psi (×1000)')
        ax.plot(t_window, contrib_cross * 1000, 'r-', label=f'Kp_cross*e_cross (×1000)')
        ax.plot(t_window, contrib_u2 * 1000, 'b-', label=f'Kd_psi*e_u2 (×1000)', alpha=0.7)
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax.set_xlabel('Time after turn (s)')
        ax.set_ylabel('Contribution to tau_diff (×1000 N·m)')
        ax.set_title('PD Steering Contributions After First Turn')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('debug_tracking.png', dpi=150)
    print("\nDiagnostic plot saved: debug_tracking.png")

    # Summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}")
    print(f"Max along-track error: {np.max(np.abs(errors_along))*100:.2f} cm")
    print(f"Max cross-track error: {np.max(np.abs(errors_cross))*100:.2f} cm")
    print(f"Max heading error: {np.max(np.abs(np.degrees(errors_psi))):.2f}°")

    # After first turn
    if turn_ends:
        first_turn = turn_ends[0]
        after_turn = slice(first_turn, min(first_turn + 500, len(errors_cross)))
        print(f"\nAfter first turn (5s window):")
        print(f"  Max along-track: {np.max(np.abs(errors_along[after_turn]))*100:.2f} cm")
        print(f"  Max cross-track: {np.max(np.abs(errors_cross[after_turn]))*100:.2f} cm")
        print(f"  Max heading: {np.max(np.abs(np.degrees(errors_psi[after_turn]))):.2f}°")

        # Check if cross-track error is growing
        cross_trend = errors_cross[after_turn]
        if len(cross_trend) > 100:
            early = np.mean(np.abs(cross_trend[:50]))
            late = np.mean(np.abs(cross_trend[-50:]))
            print(f"\n  Cross-track error trend:")
            print(f"    First 0.5s avg: {early*100:.2f} cm")
            print(f"    Last 0.5s avg: {late*100:.2f} cm")
            if late > early * 1.5:
                print(f"    WARNING: Cross-track error GROWING (not correcting!)")
            else:
                print(f"    OK: Error staying bounded or decreasing")


if __name__ == "__main__":
    run_diagnostic()
