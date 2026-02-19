"""
Dynamics verification test for WIPER robot.

This test validates the dynamics model by checking energy conservation
in the presence of friction and gravity.

Test Setup:
- Viscous friction enabled (c_d > 0)
- Coulomb friction enabled (mu_coulomb, F_normal > 0)
- Gravity enabled (g > 0)
- No motor inputs (tau_L = tau_R = 0)
- Robot starts with initial velocity moving upward

Verification:
Total Energy (E) = Kinetic (T) + Potential (U)
Dissipated Energy (W_f) = Integral of friction power:
  - Viscous: c_d * u1^2
  - Coulomb translational: mu * F_normal * |u1|
  - Coulomb rotational: mu * F_normal * r_eff * |u2|

We verify that: E(t) + W_f(t) = Constant = E(0)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from dynamics import wiper_dynamics, compute_energy
from parameters import get_default_params

def run_dynamics_verification():
    """
    Run dynamics verification test with friction and gravity.
    """
    print("=" * 60)
    print("DYNAMICS MODEL VERIFICATION")
    print("=" * 60)
    print("\nTest Configuration:")
    print("  - Viscous friction ENABLED")
    print("  - Coulomb friction ENABLED")
    print("  - Gravity ENABLED")
    print("  - No motor torques")
    print("  - Verifying: E(t) + Dissipated(t) = Constant\n")

    # ============================================
    # SETUP
    # ============================================
    
    params = get_default_params()
    # Ensure friction is enabled (default is usually 0.5, but let's be explicit)
    params['c_d'] = 0.2  # Moderate friction
    
    # Initial conditions
    # Start at bottom, moving up and rotating
    x0 = 0.0
    y0 = 0.0
    psi0 = np.pi / 2  # Pointing up
    u1_0 = 4.0        # Fast forward velocity (1 m/s)
    u2_0 = 2.0        # Fast rotation (2 rad/s)
    
    # Augmented state: [x, y, psi, u1, u2, W_dissipated]
    state0_aug = np.array([x0, y0, psi0, u1_0, u2_0, 0.0])
    
    print("Initial State:")
    print(f"  Position: ({x0:.2f}, {y0:.2f}) m")
    print(f"  Heading: {np.degrees(psi0):.1f}°")
    print(f"  Forward velocity: {u1_0:.2f} m/s")
    print(f"  Angular velocity: {u2_0:.2f} rad/s")
    
    T0, U0, E0 = compute_energy(state0_aug[:5], params)
    print(f"\nInitial Energy:")
    print(f"  Kinetic (T₀) = {T0:.6f} J")
    print(f"  Potential (U₀) = {U0:.6f} J")
    print(f"  Total (E₀) = {E0:.6f} J\n")

    # ============================================
    # SIMULATION
    # ============================================
    
    def dynamics_augmented(t, state_aug):
        # Extract robot state
        robot_state = state_aug[:5]
        u1 = robot_state[3]
        u2 = robot_state[4]

        # Get robot derivatives
        d_robot = wiper_dynamics(t, robot_state, 0.0, 0.0, params)

        # Calculate power dissipated by all friction sources
        # Power = Force * Velocity (dissipation is always positive)

        # 1. Viscous friction: P = F * v = (c_d * u1) * u1 = c_d * u1^2
        P_viscous = params['c_d'] * u1**2

        # 2. Coulomb friction (translational): P = |F| * |v| = mu * F_n * |u1|
        mu = params.get('mu_coulomb', 0.0)
        F_n = params.get('F_normal', 0.0)
        r_eff = params.get('r_eff_friction', 0.1)
        P_coulomb_trans = mu * F_n * abs(u1)

        # 3. Coulomb friction (rotational): P = |tau| * |omega| = mu * F_n * r_eff * |u2|
        P_coulomb_rot = mu * F_n * r_eff * abs(u2)

        # Total dissipation rate
        d_W_diss = P_viscous + P_coulomb_trans + P_coulomb_rot

        return np.concatenate([d_robot, [d_W_diss]])

    t_span = (0.0, 5.0)
    t_eval = np.linspace(t_span[0], t_span[1], 1000)
    
    print("Running simulation...")
    sol = solve_ivp(
        dynamics_augmented,
        t_span,
        state0_aug,
        method='DOP853',
        t_eval=t_eval,
        rtol=1e-9,
        atol=1e-12
    )
    
    if not sol.success:
        print(f"Integration failed: {sol.message}")
        return

    # ============================================
    # ANALYSIS
    # ============================================
    
    t = sol.t
    # Extract states
    x = sol.y[0]
    y = sol.y[1]
    psi = sol.y[2]
    u1 = sol.y[3]
    u2 = sol.y[4]
    W_diss = sol.y[5]
    
    # Compute energy at each step
    T = np.zeros_like(t)
    U = np.zeros_like(t)
    E = np.zeros_like(t)
    
    for i in range(len(t)):
        T[i], U[i], E[i] = compute_energy(sol.y[:5, i], params)
        
    # Total system energy (Mechanical + Dissipated)
    E_total = E + W_diss
    
    E_drift = E_total - E_total[0]
    max_drift = np.max(np.abs(E_drift))
    
    print("\nResults:")
    print(f"  Final Kinetic Energy: {T[-1]:.6f} J")
    print(f"  Final Potential Energy: {U[-1]:.6f} J")
    print(f"  Total Dissipated Energy: {W_diss[-1]:.6f} J")
    print(f"  Max Energy Drift: {max_drift:.2e} J")
    
    tolerance = 1e-6
    if max_drift < tolerance:
        print(f"\n✅ VERIFICATION PASSED: Energy accounted for within tolerance ({tolerance:.2e} J)")
    else:
        print(f"\n❌ VERIFICATION FAILED: Drift {max_drift:.2e} J > {tolerance:.2e} J")

    # ============================================
    # VISUALIZATION
    # ============================================
    
    fig = plt.figure(figsize=(15, 10))
    
    # 1. Trajectory
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(x, y, 'b-', label='Trajectory')
    ax1.plot(x[0], y[0], 'go', label='Start')
    ax1.plot(x[-1], y[-1], 'ro', label='End')
    ax1.set_title('Robot Trajectory')
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('y (m)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.axis('equal')
    
    # 2. Energy Components
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(t, T, 'r--', label='Kinetic (T)')
    ax2.plot(t, U, 'g--', label='Potential (U)')
    ax2.plot(t, E, 'b-', label='Mechanical (E=T+U)')
    ax2.set_title('Energy Components')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Energy (J)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. Conservation Check
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(t, E_total, 'k-', linewidth=2, label='E + Dissipated')
    ax3.plot(t, np.full_like(t, E_total[0]), 'r:', label='Initial Energy')
    ax3.set_title('Total System Energy')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Energy (J)')
    # Set y-limits to show scale if it's very flat
    mean_E = np.mean(E_total)
    ax3.set_ylim(mean_E - 1e-5, mean_E + 1e-5)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 4. Velocities
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(t, u1, 'b-', label='Forward (u1)')
    ax4.plot(t, u2, 'r-', label='Angular (u2)')
    ax4.set_title('Velocities (Damping Check)')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Velocity')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # 5. Dissipated Energy
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(t, W_diss, 'k-', label='Dissipated (Friction)')
    ax5.fill_between(t, W_diss, alpha=0.1, color='k')
    ax5.set_title('Cumulative Dissipated Energy')
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Energy (J)')
    ax5.grid(True, alpha=0.3)
    
    # 6. Drift Error
    ax6 = plt.subplot(2, 3, 6)
    ax6.plot(t, (E_total - E_total[0]) * 1e6, 'r-')
    ax6.set_title('Numerical Drift Error')
    ax6.set_xlabel('Time (s)')
    ax6.set_ylabel('Error (μJ)')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dynamics_verification.png', dpi=150)
    print("✓ Plot saved: dynamics_verification.png")
    # plt.show() # Commented out for headless environment

if __name__ == "__main__":
    run_dynamics_verification()
