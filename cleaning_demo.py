"""
Cleaning trajectory demo animation for WIPER robot.
Creates a GIF showing the robot cleaning a classroom whiteboard.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
from matplotlib.path import Path
from scipy.integrate import solve_ivp

from dynamics import wiper_dynamics
from parameters import get_default_params, get_visualization_params, get_cleaning_params
from pd_plus_controller import PDPlusController
from cleaning_trajectory import generate_cleaning_trajectory
from robot_visualization import WiperRobotVisualizer


def run_cleaning_demo(target_duration=30):
    """
    Run cleaning simulation and create animation.

    Args:
        target_duration: Target GIF duration in seconds (real-time)
    """
    print("=" * 50)
    print("CLEANING DEMO ANIMATION")
    print("=" * 50)

    # Setup
    params = get_default_params()
    vis_params = get_visualization_params()
    cleaning_params = get_cleaning_params()
    dt = 0.01

    # Board dimensions (classroom whiteboard)
    board_width = cleaning_params.board_width
    board_height = cleaning_params.board_height

    print(f"\nBoard: {board_width*100:.0f} x {board_height*100:.0f} cm")

    # Generate trajectory - first pass to get total path length/duration
    # Then scale velocity so the trajectory completes in exactly target_duration
    print("\nGenerating trajectory...")
    t_ref_initial, _ = generate_cleaning_trajectory(
        board_width=board_width,
        board_height=board_height,
        sweep_spacing=cleaning_params.sweep_spacing,
        sweep_velocity=cleaning_params.sweep_velocity,
        turn_radius=cleaning_params.turn_radius
    )

    # Scale velocity to hit target duration
    initial_duration = t_ref_initial[-1]
    velocity_scale = initial_duration / target_duration
    adjusted_velocity = cleaning_params.sweep_velocity * velocity_scale

    t_ref, ref_traj = generate_cleaning_trajectory(
        board_width=board_width,
        board_height=board_height,
        sweep_spacing=cleaning_params.sweep_spacing,
        sweep_velocity=adjusted_velocity,
        turn_radius=cleaning_params.turn_radius
    )

    print(f"Trajectory duration: {t_ref[-1]:.1f}s (velocity: {adjusted_velocity*100:.1f} cm/s)")

    # Run simulation
    print("Running simulation...")
    controller = PDPlusController(params)
    state = ref_traj[0].copy()

    states = [state.copy()]
    controls = []

    for i in range(len(t_ref) - 1):
        ref_state = ref_traj[i]
        ref_state_next = ref_traj[min(i + 1, len(ref_traj) - 1)]
        tau_L, tau_R = controller.compute_control(state, ref_state, ref_state_next, dt)

        sol = solve_ivp(
            lambda t, y: wiper_dynamics(t, y, tau_L, tau_R, params),
            (0, dt), state, method='RK45'
        )
        state = sol.y[:, -1]
        states.append(state.copy())
        controls.append([tau_L, tau_R])

        if i % 1000 == 0:
            print(f"  Step {i}/{len(t_ref)}")

    states = np.array(states)
    controls = np.array(controls)
    t = np.array([i * dt for i in range(len(states))])

    print(f"Simulation complete: {len(states)} frames")

    # Create animation
    create_cleaning_animation(
        t, states, controls, ref_traj, params,
        board_width, board_height,
        target_duration=target_duration
    )


def create_cleaning_animation(t, states, controls, ref_traj, params,
                               board_width, board_height,
                               target_duration=30):
    """Create the cleaning animation GIF."""
    print("\nCreating animation...")

    vis_params = get_visualization_params()

    # Transform to wheel axle position
    m1 = params['m1']
    psi_all = states[:, 2]
    x_axle = states[:, 0] + m1 * np.cos(psi_all)
    y_axle = states[:, 1] + m1 * np.sin(psi_all)

    # Calculate frame sampling for real-time playback
    total_frames = len(t)
    fps = 12  # Reduced from 15 for smaller file size
    sim_duration = t[-1]

    # Use all frames - velocity was already scaled to match target_duration
    frame_skip = max(1, int(total_frames / (target_duration * fps)))
    frame_indices = list(range(0, total_frames, frame_skip))

    print(f"Simulation time: {sim_duration:.1f}s")
    print(f"Animation frames: {len(frame_indices)}")
    print(f"Expected GIF duration: {len(frame_indices)/fps:.1f}s")

    # Setup figure - minimal margins, no axes
    # Figure size proportional to board aspect ratio
    fig_height = 10
    fig_width = fig_height * (board_width / board_height) + 0.5  # Small extra for margin
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')

    # Create "dirty" whiteboard with text
    # Higher resolution for crisper text (1mm per pixel instead of 2mm)
    resolution = 0.001  # 1mm per pixel for sharper text
    grid_w = int(board_width / resolution)
    grid_h = int(board_height / resolution)

    # Start with white board
    board_state = np.ones((grid_h, grid_w, 3))

    # Add text to the whiteboard using matplotlib text rendering
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Create text on a figure matching the EXACT grid dimensions
    # This avoids downsampling which causes pixelation
    text_dpi = 100
    fig_temp = Figure(figsize=(grid_w / text_dpi, grid_h / text_dpi), dpi=text_dpi)
    canvas = FigureCanvasAgg(fig_temp)
    ax_temp = fig_temp.add_axes([0, 0, 1, 1])  # Fill entire figure, no margins
    ax_temp.set_xlim(0, 1)
    ax_temp.set_ylim(0, 1)
    ax_temp.set_aspect('equal')
    ax_temp.axis('off')
    ax_temp.set_facecolor('white')
    fig_temp.patch.set_facecolor('white')

    # Text layout - "used whiteboard" style with project content
    # Compact layout to avoid overlap, positioned toward left side
    texts = [
        # Header - course info (top row)
        {'text': 'EK505 Final Project', 'pos': (0.08, 0.94), 'size': 32, 'color': '#1a1a8a', 'weight': 'bold'},
        {'text': 'WIPER Robot', 'pos': (0.48, 1.08), 'size': 32, 'color': '#004790', 'weight': 'bold'},

        # The Lagrangian - main result
        {'text': 'Lagrangian:', 'pos': (0.08, 0.88), 'size': 20, 'color': '#006400', 'weight': 'bold'},
        {'text': 'L = ½m(u₁² + m₁²u₂²) + ½Iu₂² − mgy', 'pos': (0.08, 0.82), 'size': 22, 'color': '#8b0000', 'weight': 'normal'},

        # Constraint
        {'text': 'Nonholonomic constraint:', 'pos': (0.08, 0.72), 'size': 18, 'color': '#006400', 'weight': 'bold'},
        {'text': 'ẋ sinψ − ẏ cosψ + m₁ψ̇ = 0', 'pos': (0.08, 0.66), 'size': 20, 'color': '#8b0000', 'weight': 'normal'},

        # Dynamics equations (right column)
        {'text': 'Dynamics:', 'pos': (0.54, 0.71), 'size': 20, 'color': '#006400', 'weight': 'bold'},
        {'text': 'mü₁ = τ/R − cᵤu₁ − μFₙ', 'pos': (0.54, 0.65), 'size': 18, 'color': '#333333', 'weight': 'normal'},
        {'text': '      − mm₁u₂² − mg sinψ', 'pos': (0.54, 0.61), 'size': 18, 'color': '#333333', 'weight': 'normal'},
        {'text': 'Jü₂ = τL/2R + mm₁u₁u₂', 'pos': (0.54, 0.51), 'size': 18, 'color': '#333333', 'weight': 'normal'},
        {'text': '      + mgm₁ cosψ', 'pos': (0.54, 0.47), 'size': 18, 'color': '#333333', 'weight': 'normal'},

        {'text': 'Progress:', 'pos': (0.08, 0.54), 'size': 20, 'color': '#006400', 'weight': 'bold'},
        {'text': '✓ Derive EOM', 'pos': (0.10, 0.48), 'size': 18, 'color': '#555555', 'weight': 'normal'},
        {'text': '✓ Simulation', 'pos': (0.10, 0.42), 'size': 18, 'color': '#555555', 'weight': 'normal'},
        {'text': '✓ PD+ controller', 'pos': (0.10, 0.36), 'size': 18, 'color': '#555555', 'weight': 'normal'},
        {'text': '✓ Coulomb friction', 'pos': (0.10, 0.30), 'size': 18, 'color': '#555555', 'weight': 'normal'},
        {'text': '→ Present!', 'pos': (0.10, 0.24), 'size': 18, 'color': '#1a1a8a', 'weight': 'bold'},

        {'text': 'It works!', 'pos': (0.55, 0.14), 'size': 28, 'color': '#006400', 'weight': 'bold'},
    ]

    for txt in texts:
        ax_temp.text(txt['pos'][0], txt['pos'][1], txt['text'],
                    fontsize=txt['size'], color=txt['color'],
                    fontweight=txt['weight'], family='sans-serif')

    # Render to array
    canvas.draw()
    text_img = np.array(canvas.buffer_rgba())[:, :, :3]  # Drop alpha

    # Flip vertically to correct orientation (canvas renders top-down)
    text_img = np.flipud(text_img)

    # Resize to match board grid
    from PIL import Image
    text_pil = Image.fromarray(text_img)
    text_pil = text_pil.resize((grid_w, grid_h), Image.Resampling.LANCZOS)
    board_state = np.array(text_pil) / 255.0

    # Display the dirty board
    board_img = ax.imshow(board_state, extent=[-board_width/2, board_width/2,
                                                -board_height/2, board_height/2],
                          origin='lower', aspect='auto', zorder=0)

    # Board border with rounded corners
    board_border = FancyBboxPatch(
        (-board_width/2, -board_height/2), board_width, board_height,
        boxstyle="round,pad=0.002,rounding_size=0.015",
        facecolor='none', edgecolor='#333333', linewidth=3, zorder=1
    )
    ax.add_patch(board_border)

    # Robot visualization using shared visualizer
    visualizer = WiperRobotVisualizer(params, vis_params)
    robot_patches = visualizer._create_robot_patches()
    for patch in robot_patches:
        ax.add_patch(patch)

    # Robot body dimensions for cleaning footprint
    L = vis_params.robot_length
    W = vis_params.robot_width
    half_l = L / 2
    half_w = W / 2

    # === PRE-COMPUTE CLEANING COVERAGE ===
    # Create a list of cleaning masks for each simulation step using polygon fill
    print("Pre-computing cleaning coverage...")
    cleaning_step = 5  # Sample every 5 steps for performance
    cleaned_masks = []  # List of (step_idx, mask) tuples

    # Robot corners in body frame (used for polygon fill)
    corners_body = np.array([
        [-half_l, -half_w],
        [half_l, -half_w],
        [half_l, half_w],
        [-half_l, half_w],
    ])

    for step_idx in range(0, len(x_axle), cleaning_step):
        cx = x_axle[step_idx]
        cy = y_axle[step_idx]
        psi_c = states[step_idx, 2]
        cos_psi = np.cos(psi_c)
        sin_psi = np.sin(psi_c)

        # Rotate and translate corners to world frame
        rot = np.array([[cos_psi, -sin_psi], [sin_psi, cos_psi]])
        corners_world = (rot @ corners_body.T).T + np.array([cx, cy])

        # Convert to grid coordinates
        corners_grid = np.column_stack([
            (corners_world[:, 0] + board_width/2) / resolution,
            (corners_world[:, 1] + board_height/2) / resolution
        ])

        # Create polygon path for efficient point-in-polygon testing
        robot_path = Path(corners_grid)

        # Get bounding box to limit point checking
        min_x, min_y = corners_grid.min(axis=0).astype(int)
        max_x, max_y = corners_grid.max(axis=0).astype(int)
        min_x, min_y = max(0, min_x), max(0, min_y)
        max_x, max_y = min(grid_w, max_x + 1), min(grid_h, max_y + 1)

        # Create grid of points in bounding box
        xx, yy = np.meshgrid(np.arange(min_x, max_x), np.arange(min_y, max_y))
        points = np.column_stack([xx.ravel(), yy.ravel()])

        # Check which points are inside polygon
        inside = robot_path.contains_points(points)
        inside_points = points[inside]

        # Create mask for this step
        step_mask = np.zeros((grid_h, grid_w), dtype=bool)
        for px, py in inside_points:
            step_mask[int(py), int(px)] = True

        cleaned_masks.append((step_idx, step_mask))

    # Cumulative cleaning mask (pre-computed for each frame)
    cumulative_clean = np.zeros((grid_h, grid_w), dtype=bool)

    # === TRAJECTORY OVERLAY ===
    # Reference trajectory (light dashed line)
    ax.plot(ref_traj[:, 0], ref_traj[:, 1],
            color='#888888', linestyle='--', linewidth=1, alpha=0.4, zorder=2)

    # Actual path trace (builds up during animation)
    trace_line, = ax.plot([], [], color='#004790', linewidth=1.5, alpha=0.7, zorder=3)

    # Time text (subtle, in corner)
    time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                        fontsize=10, verticalalignment='top',
                        fontfamily='monospace', color='#333333',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  edgecolor='#cccccc', alpha=0.9))

    plt.tight_layout(pad=0.1)

    # Keep track of last cleaned mask index
    last_mask_idx = [0]  # Use list to allow nonlocal modification

    def init():
        return (*robot_patches, time_text, board_img, trace_line)

    def update(frame_num):
        nonlocal board_state

        idx = frame_indices[frame_num]
        state = states[idx]

        x, y, psi = x_axle[idx], y_axle[idx], state[2]

        # === CLEAN THE BOARD using pre-computed masks ===
        # Find all masks up to current simulation index
        while last_mask_idx[0] < len(cleaned_masks) and cleaned_masks[last_mask_idx[0]][0] <= idx:
            mask_step_idx, mask = cleaned_masks[last_mask_idx[0]]
            # Apply this mask - set cleaned areas to white
            board_state[mask] = [1.0, 1.0, 1.0]
            last_mask_idx[0] += 1

        # Update the board image
        board_img.set_array(board_state)

        # Update robot using shared visualizer
        visualizer._update_robot_patches(robot_patches, x, y, psi)

        # Update trajectory trace
        trace_indices = frame_indices[:frame_num + 1]
        trace_line.set_data(x_axle[trace_indices], y_axle[trace_indices])

        # Update time text
        sim_time = t[idx]
        time_text.set_text(f'{sim_time:.1f}s')

        return (*robot_patches, time_text, board_img, trace_line)

    print("Rendering frames...")
    ani = animation.FuncAnimation(
        fig, update, frames=len(frame_indices),
        init_func=init, blit=False, interval=1000/fps
    )

    output_path = 'demos/cleaning_demo.gif'
    print(f"Saving to {output_path}...")
    ani.save(output_path, writer='pillow', fps=fps)
    print(f"Done! GIF saved to {output_path}")

    plt.close()


if __name__ == "__main__":
    run_cleaning_demo(target_duration=30)
