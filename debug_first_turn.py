"""
Focused debug: trace exactly what happens step-by-step after first turn.
"""

import numpy as np
from scipy.integrate import solve_ivp

from dynamics import wiper_dynamics
from parameters import get_default_params, get_cleaning_params
from pd_plus_controller import PDPlusController
from cleaning_trajectory import generate_cleaning_trajectory


def debug_first_turn():
    params = get_default_params()
    cleaning_params = get_cleaning_params()
    dt = 0.01

    t_ref, ref_traj = generate_cleaning_trajectory(
        board_width=cleaning_params.board_width,
        board_height=cleaning_params.board_height,
        sweep_spacing=cleaning_params.sweep_spacing,
        sweep_velocity=cleaning_params.sweep_velocity,
        turn_radius=cleaning_params.turn_radius
    )

    controller = PDPlusController(params)
    m1 = params['m1']

    # Find where first turn ends (u2_ref goes from non-zero to ~zero)
    for i in range(1, len(ref_traj)):
        if abs(ref_traj[i-1, 4]) > 0.1 and abs(ref_traj[i, 4]) < 0.05:
            turn_end_idx = i
            break

    print(f"First turn ends at index {turn_end_idx}, t={turn_end_idx * dt:.2f}s")
    print(f"Reference at turn end: psi={np.degrees(ref_traj[turn_end_idx, 2]):.2f}°, u2={ref_traj[turn_end_idx, 4]:.4f}")

    # Run simulation up to turn end
    state = ref_traj[0].copy()
    for i in range(turn_end_idx):
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]
        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt), state, method='RK45'
        )
        state = sol.y[:, -1]

    print(f"\n{'='*70}")
    print("STATE AT TURN END:")
    print(f"{'='*70}")
    print(f"  Actual:    psi={np.degrees(state[2]):.4f}°, u2={state[4]:.6f} rad/s")
    print(f"  Reference: psi={np.degrees(ref_traj[turn_end_idx, 2]):.4f}°, u2={ref_traj[turn_end_idx, 4]:.6f} rad/s")

    # Now trace 20 steps in detail
    print(f"\n{'='*70}")
    print("STEP-BY-STEP TRACE (20 steps after turn):")
    print(f"{'='*70}")

    for step in range(20):
        i = turn_end_idx + step
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]

        # Compute errors
        e_along, e_cross, e_psi, e_u1, e_u2 = controller.compute_errors(state, ref_state)

        # Compute control components manually
        psi = state[2]
        tau_L_g, tau_R_g = controller.compute_gravity_compensation(psi)
        tau_diff_g = tau_R_g - tau_L_g

        tau_L_f, tau_R_f = controller.compute_friction_compensation(ref_state[3], ref_state[4])
        tau_diff_f = tau_R_f - tau_L_f

        Kp_psi = controller.gains['Kp_psi']
        Kp_cross = controller.gains['Kp_cross']
        Kd_psi = controller.gains['Kd_psi']

        tau_diff_psi = Kp_psi * e_psi
        tau_diff_cross = Kp_cross * e_cross
        tau_diff_u2 = Kd_psi * e_u2
        tau_diff_pd = tau_diff_psi + tau_diff_cross + tau_diff_u2

        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)
        tau_diff = tau_R - tau_L

        # Compute what dynamics will do
        J = params['m'] * params['m1']**2 + params['I']
        R = params['R']
        L = params['L']
        m = params['m']
        g = params['g']
        mu = params['mu_coulomb']
        F_n = params['F_normal']
        r_eff = params['r_eff_friction']

        # Terms in du2/dt equation
        thrust_term = (tau_diff * L) / (2 * R)
        gravity_term = m * g * m1 * np.cos(psi)
        coriolis_term = m * m1 * state[3] * state[4]
        coulomb_term = -mu * F_n * r_eff * np.tanh(state[4] / 0.05)

        du2_dt = (1/J) * (thrust_term + coulomb_term + coriolis_term + gravity_term)

        if step < 5 or step % 5 == 0:
            print(f"\n--- Step {step} (t={(i)*dt:.3f}s) ---")
            print(f"  State: psi={np.degrees(psi):.3f}°, u2={state[4]:.6f} rad/s")
            print(f"  Ref:   psi={np.degrees(ref_state[2]):.3f}°, u2={ref_state[4]:.6f} rad/s")
            print(f"  Errors: e_psi={np.degrees(e_psi):.3f}°, e_cross={e_cross*100:.3f}cm")
            print(f"  Control breakdown:")
            print(f"    tau_diff_g (gravity):  {tau_diff_g:+.6f} N·m")
            print(f"    tau_diff_f (friction): {tau_diff_f:+.6f} N·m")
            print(f"    tau_diff_psi:          {tau_diff_psi:+.6f} N·m (Kp={Kp_psi})")
            print(f"    tau_diff_cross:        {tau_diff_cross:+.6f} N·m (Kp={Kp_cross})")
            print(f"    tau_diff_u2:           {tau_diff_u2:+.6f} N·m")
            print(f"    TOTAL tau_diff:        {tau_diff:+.6f} N·m")
            print(f"  Dynamics terms (in du2/dt):")
            print(f"    Thrust:   {thrust_term:+.6f}")
            print(f"    Gravity:  {gravity_term:+.6f}")
            print(f"    Coulomb:  {coulomb_term:+.6f}")
            print(f"    Coriolis: {coriolis_term:+.6f}")
            print(f"    => du2/dt = {du2_dt:+.4f} rad/s²")

        # Integrate
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt), state, method='RK45'
        )
        state = sol.y[:, -1]


if __name__ == "__main__":
    debug_first_turn()
