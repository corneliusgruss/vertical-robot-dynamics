import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
from scipy.integrate import solve_ivp
from dynamics import wiper_dynamics
from parameters import get_default_params, get_simulation_params, get_visualization_params
from pd_plus_controller import PDPlusController
from test_pd_plus import generate_figure8_trajectory
from robot_visualization import WiperRobotVisualizer
import time


def run_simulation():
    print("Generating Trajectory...")
    sim_params = get_simulation_params()
    vis_params = get_visualization_params()

    dt = 0.01  # Use small timestep for stable control
    t_total = 15.0  # Complete figure-8 in 15 seconds
    t_ref, ref_traj = generate_figure8_trajectory(
        t_total, 
        dt, 
        scale_x=vis_params.trajectory_scale_x, 
        scale_y=vis_params.trajectory_scale_y
    )
    
    # Reference trajectory is for the wheel axle center (where we want the robot to go)
    # No COM shift needed - we track wheel axle position for control
    params = get_default_params()

    print("Initializing Controller...")
    controller = PDPlusController(params)
    
    # Initial state
    state = ref_traj[0].copy()
    
    history_state = [state]
    history_control = [] # [tau_L, tau_R]
    history_time = [0.0]
    
    print("Running Simulation...")
    start_time = time.time()
    
    for i in range(len(t_ref) - 1):
        # Reference states for feedforward
        ref_current = ref_traj[i]
        ref_next = ref_traj[min(i + 1, len(ref_traj) - 1)]

        # PD+ Control: Gravity compensation + feedforward + PD feedback
        tau_L, tau_R = controller.compute_control(state, ref_current, ref_next, dt)
        
        # Simulate
        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt),
            state,
            method='RK45'
        )
        state = sol.y[:, -1]
        
        history_state.append(state)
        history_control.append([tau_L, tau_R])
        history_time.append(t_ref[i] + dt)
        
        if i % 20 == 0:
            print(f"Step {i}/{len(t_ref)}")
            
    print(f"Simulation done in {time.time() - start_time:.2f}s")
    
    return np.array(history_time), np.array(history_state), np.array(history_control), ref_traj, params

def create_animation(t, states, controls, ref_traj, params):
    print("Creating Animation...")

    vis_params = get_visualization_params()

    # Transform COM to wheel axle position for plotting
    m1 = params['m1']
    psi_all = states[:, 2]
    x_axle = states[:, 0] + m1 * np.cos(psi_all)
    y_axle = states[:, 1] + m1 * np.sin(psi_all)

    # Frame sampling for real-time playback
    fps = 20
    sim_duration = t[-1]
    total_frames = len(t)
    # Skip frames to match real-time: we want sim_duration * fps frames
    target_frames = int(sim_duration * fps)
    frame_skip = max(1, total_frames // target_frames)
    frame_indices = list(range(0, total_frames, frame_skip))
    print(f"Simulation: {sim_duration:.1f}s, {total_frames} steps -> {len(frame_indices)} animation frames")

    # Create shared visualizer
    visualizer = WiperRobotVisualizer(params, vis_params)

    # Colors matching slide theme
    COLOR_PRIMARY = '#3d85c6'    # Blue
    COLOR_SECONDARY = '#c949cd'  # Purple/magenta

    # Setup Figure with GridSpec - tighter layout
    fig = plt.figure(figsize=(9, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1], wspace=0.3)

    # Main Plot (Trajectory) - condensed x limits for figure-8
    ax_main = fig.add_subplot(gs[0, 0])
    ax_main.set_aspect('equal')
    ax_main.set_xlim(-1.0, 1.0)
    ax_main.set_ylim(-1.6, 1.6)
    ax_main.grid(True, alpha=0.3)
    ax_main.set_xlabel("X (m)")
    ax_main.set_ylabel("Y (m)")
    ax_main.set_facecolor('#f5f5f5')

    # Control Plot (Bar Chart) - no title
    tau_max = params['tau_max']
    tau_min = params['tau_min']
    ax_ctrl = fig.add_subplot(gs[0, 1])
    ax_ctrl.set_ylim(tau_min * 1.2, tau_max * 1.2)
    ax_ctrl.set_xlim(-0.5, 1.5)
    ax_ctrl.set_xticks([0, 1])
    ax_ctrl.set_xticklabels(['Left', 'Right'])
    ax_ctrl.set_ylabel("Torque (N·m)")
    ax_ctrl.axhline(y=tau_max, color='gray', linestyle='--', alpha=0.5)
    ax_ctrl.axhline(y=tau_min, color='gray', linestyle='--', alpha=0.5)
    ax_ctrl.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax_ctrl.grid(True, axis='y', alpha=0.3)

    # Reference trajectory
    ax_main.plot(ref_traj[:, 0], ref_traj[:, 1], 'k--', alpha=0.3, linewidth=1, label='Reference')

    # Gravity Arrow (inside graph, top-right area)
    arrow_x = 0.75
    arrow_y = 1.35
    ax_main.annotate('', xy=(arrow_x, arrow_y - 0.25), xytext=(arrow_x, arrow_y + 0.05),
                     arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax_main.text(arrow_x + 0.08, arrow_y - 0.1, 'g', fontsize=14, fontweight='bold', style='italic')

    # Robot patches using shared visualizer
    robot_patches = visualizer._create_robot_patches()
    for patch in robot_patches:
        ax_main.add_patch(patch)

    # Trajectory trace
    trace, = ax_main.plot([], [], color='#004790', linewidth=1.5, alpha=0.6)

    # Time text
    info_text = ax_main.text(0.02, 0.95, '', transform=ax_main.transAxes,
                             fontsize=11, fontfamily='monospace',
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Control bars
    bars = ax_ctrl.bar([0, 1], [0, 0], color=['#004790', '#004790'], width=0.5)

    fig.subplots_adjust(left=0.08, right=0.95, top=0.95, bottom=0.08)

    def init():
        return (*robot_patches, trace, info_text, *bars)

    def update(frame_num):
        idx = frame_indices[frame_num]
        state = states[idx]
        ctrl = controls[min(idx, len(controls)-1)]

        x, y, psi = x_axle[idx], y_axle[idx], state[2]

        # Update robot using shared visualizer
        visualizer._update_robot_patches(robot_patches, x, y, psi)

        # Update control bars
        bars[0].set_height(ctrl[0])
        bars[1].set_height(ctrl[1])
        bars[0].set_color('#3d85c6' if ctrl[0] >= 0 else '#c949cd')
        bars[1].set_color('#3d85c6' if ctrl[1] >= 0 else '#c949cd')

        # Update trace (use all indices up to current for smooth trail)
        trace_indices = frame_indices[:frame_num + 1]
        trace.set_data(x_axle[trace_indices], y_axle[trace_indices])

        # Update time
        info_text.set_text(f"Time: {t[idx]:.1f}s")

        return (*robot_patches, trace, info_text, *bars)

    ani = animation.FuncAnimation(fig, update, frames=len(frame_indices), init_func=init, blit=True, interval=1000/fps)

    print("Saving video...")
    ani.save('demos/robot_control_demo.gif', writer='pillow', fps=fps)
    print("Video saved to demos/robot_control_demo.gif")

if __name__ == "__main__":
    t, states, controls, ref_traj, params = run_simulation()
    create_animation(t, states, controls, ref_traj, params)
