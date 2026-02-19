"""
Quick preview of the whiteboard text layout without running full animation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from parameters import get_default_params, get_visualization_params, get_cleaning_params
from cleaning_trajectory import generate_cleaning_trajectory
from robot_visualization import WiperRobotVisualizer


def preview_whiteboard():
    """Generate a single frame preview of the cleaning demo."""

    params = get_default_params()
    vis_params = get_visualization_params()
    cleaning_params = get_cleaning_params()

    board_width = cleaning_params.board_width
    board_height = cleaning_params.board_height

    # Generate trajectory just to get starting position
    t_ref, ref_traj = generate_cleaning_trajectory(
        board_width=board_width,
        board_height=board_height,
        sweep_spacing=cleaning_params.sweep_spacing,
        sweep_velocity=cleaning_params.sweep_velocity,
        turn_radius=cleaning_params.turn_radius
    )

    # Setup figure
    fig_height = 10
    fig_width = fig_height * (board_width / board_height) + 0.5
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    margin = 0.02
    ax.set_xlim(-board_width/2 - margin, board_width/2 + margin)
    ax.set_ylim(-board_height/2 - margin, board_height/2 + margin)
    ax.axis('off')
    ax.set_facecolor('#e0e0e0')

    # Create whiteboard with text
    resolution = 0.001
    grid_w = int(board_width / resolution)
    grid_h = int(board_height / resolution)

    # Create text figure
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

    texts = [
        # Header - course info (top row)
        {'text': 'EK505 Final Project', 'pos': (0.08, 0.94), 'size': 32, 'color': '#1a1a8a', 'weight': 'bold'},
        {'text': 'WIPER Robot', 'pos': (0.50, 1.08), 'size': 32, 'color': '#004790', 'weight': 'bold'},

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
    text_img = np.array(canvas.buffer_rgba())[:, :, :3]
    text_img = np.flipud(text_img)

    # Resize to match board grid
    text_pil = Image.fromarray(text_img)
    text_pil = text_pil.resize((grid_w, grid_h), Image.Resampling.LANCZOS)
    board_state = np.array(text_pil) / 255.0

    # Display the board
    ax.imshow(board_state, extent=[-board_width/2, board_width/2,
                                    -board_height/2, board_height/2],
              origin='lower', aspect='auto', zorder=0)

    # Board border
    board_border = FancyBboxPatch(
        (-board_width/2, -board_height/2), board_width, board_height,
        boxstyle="round,pad=0.002,rounding_size=0.015",
        facecolor='none', edgecolor='#333333', linewidth=3, zorder=1
    )
    ax.add_patch(board_border)

    # Draw robot at starting position
    visualizer = WiperRobotVisualizer(params, vis_params)
    robot_patches = visualizer._create_robot_patches()
    for patch in robot_patches:
        ax.add_patch(patch)

    # Position robot at start
    m1 = params['m1']
    start_state = ref_traj[0]
    x_axle = start_state[0] + m1 * np.cos(start_state[2])
    y_axle = start_state[1] + m1 * np.sin(start_state[2])
    visualizer._update_robot_patches(robot_patches, x_axle, y_axle, start_state[2])

    # Reference trajectory preview
    ax.plot(ref_traj[:, 0], ref_traj[:, 1],
            color='#888888', linestyle='--', linewidth=1, alpha=0.4, zorder=2)

    plt.tight_layout(pad=0.1)
    plt.savefig('whiteboard_preview.png', dpi=150)
    print("Preview saved to: whiteboard_preview.png")
    plt.show()


if __name__ == "__main__":
    preview_whiteboard()
