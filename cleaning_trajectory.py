"""
Cleaning trajectory generator for WIPER robot.

Generates boustrophedon (lawnmower) pattern trajectories for whiteboard cleaning.
The trajectory accounts for robot width and generates smooth, feasible paths
with proper turn radii for the nonholonomic differential drive robot.
"""

import numpy as np
from parameters import get_cleaning_params, get_visualization_params


def generate_cleaning_trajectory(
    t_total=30.0,
    dt=0.01,
    board_width=None,
    board_height=None,
    sweep_spacing=None,
    sweep_velocity=None,
    turn_radius=None,
    start_corner='bottom_left'
):
    """
    Generate a boustrophedon (lawnmower) cleaning trajectory.

    The robot sweeps horizontally across the board, then makes a U-turn
    and sweeps back, progressively moving up the board.

    The trajectory ensures the robot body never crosses or touches the
    whiteboard border, accounting for robot dimensions during U-turns.

    Args:
        t_total: Maximum trajectory time (s) - trajectory may be shorter
        dt: Time step (s)
        board_width: Width of cleaning area (m) - defaults to CleaningParams
        board_height: Height of cleaning area (m) - defaults to CleaningParams
        sweep_spacing: Vertical distance between sweeps (m) - defaults to CleaningParams
        sweep_velocity: Forward velocity during sweeps (m/s) - defaults to CleaningParams
        turn_radius: Radius of U-turns (m) - defaults to CleaningParams
        start_corner: Starting corner ('bottom_left' or 'bottom_right')

    Returns:
        t: Time array
        trajectory: Array of shape (N, 5) with columns [x, y, psi, u1, u2]
    """
    # Use centralized defaults from CleaningParams
    cleaning = get_cleaning_params()
    vis_params = get_visualization_params()

    if board_width is None:
        board_width = cleaning.board_width
    if board_height is None:
        board_height = cleaning.board_height
    if sweep_spacing is None:
        sweep_spacing = cleaning.sweep_spacing
    if sweep_velocity is None:
        sweep_velocity = cleaning.sweep_velocity
    if turn_radius is None:
        turn_radius = cleaning.turn_radius

    # Robot body dimensions for collision avoidance
    robot_half_width = vis_params.robot_width / 2
    robot_half_length = vis_params.robot_length / 2
    robot_max_extent = max(robot_half_width, robot_half_length)

    # Margin calculation:
    # - During horizontal sweeps (heading 0 or π), robot extends vertically by robot_half_width
    # - At turn apex (heading ±π/2), robot extends vertically by robot_half_length
    # - During turns, robot center moves beyond sweep endpoint by turn_radius
    # - At turn apex, robot extends horizontally by robot_half_width
    safety_margin = 0.01  # 1cm extra safety

    # Horizontal: turn_radius (center displacement) + max body extent + safety
    horizontal_margin = turn_radius + robot_max_extent + safety_margin
    # Vertical: max body extent (robot_half_width during horizontal sweeps) + safety
    vertical_margin = robot_max_extent + safety_margin

    # Calculate number of sweeps needed for effective height
    effective_height = board_height - 2 * vertical_margin
    n_sweeps = int(np.ceil(effective_height / sweep_spacing)) + 1
    actual_spacing = effective_height / (n_sweeps - 1) if n_sweeps > 1 else effective_height

    # Velocities
    turn_velocity = sweep_velocity * cleaning.turn_velocity_ratio  # Slower during turns
    omega_turn = turn_velocity / turn_radius  # Angular velocity during turns

    # Build trajectory as list of segments
    segments = []

    # Sweep line boundaries (inset from board edges)
    x_left = -board_width/2 + horizontal_margin
    x_right = board_width/2 - horizontal_margin
    y_bottom = -board_height/2 + vertical_margin
    y_top = board_height/2 - vertical_margin

    # Starting position
    if start_corner == 'bottom_left':
        x_start, y_start = x_left, y_bottom
        direction = 1  # Moving right initially
    else:
        x_start, y_start = x_right, y_bottom
        direction = -1  # Moving left initially

    current_y = y_start

    for sweep_idx in range(n_sweeps):

        if direction == 1:  # Moving right
            segments.append({
                'type': 'line',
                'start': (x_left, current_y),
                'end': (x_right, current_y),
                'psi': 0,  # Heading right
                'velocity': sweep_velocity
            })
        else:  # Moving left
            segments.append({
                'type': 'line',
                'start': (x_right, current_y),
                'end': (x_left, current_y),
                'psi': np.pi,  # Heading left
                'velocity': sweep_velocity
            })

        # U-turn (if not last sweep)
        if sweep_idx < n_sweeps - 1:
            next_y = current_y + actual_spacing

            # Ensure turn fits within spacing
            effective_turn_radius = min(turn_radius, actual_spacing / 2)

            if direction == 1:  # At right edge, turn left (CCW)
                segments.append({
                    'type': 'turn',
                    'center': (x_right, current_y + effective_turn_radius),
                    'radius': effective_turn_radius,
                    'start_angle': -np.pi/2,  # Starting pointing right
                    'end_angle': np.pi/2,     # Ending pointing left
                    'direction': 'ccw',
                    'velocity': turn_velocity
                })
            else:  # At left edge, turn right (CW)
                segments.append({
                    'type': 'turn',
                    'center': (x_left, current_y + effective_turn_radius),
                    'radius': effective_turn_radius,
                    'start_angle': np.pi/2 + np.pi,  # Starting pointing left
                    'end_angle': np.pi/2,            # Ending pointing right
                    'direction': 'cw',
                    'velocity': turn_velocity
                })

            current_y = next_y
            direction *= -1  # Reverse direction

    # Convert segments to trajectory points
    trajectory_points = []
    current_time = 0

    for seg in segments:
        if seg['type'] == 'line':
            # Line segment
            start = np.array(seg['start'])
            end = np.array(seg['end'])
            length = np.linalg.norm(end - start)
            duration = length / seg['velocity']

            n_points = max(int(duration / dt), 2)
            t_seg = np.linspace(0, duration, n_points)

            # Exclude last point (turn will start there)
            # Don't set psi here - will be computed from direction of travel later
            for i, t in enumerate(t_seg[:-1]):
                alpha = t / duration if duration > 0 else 0
                pos = start + alpha * (end - start)
                trajectory_points.append({
                    't': current_time + t,
                    'x': pos[0],
                    'y': pos[1],
                    'psi': None,  # Will be computed from path direction
                    'u1': seg['velocity'],
                    'u2': None   # Will be computed from psi derivative
                })

            current_time += duration

        elif seg['type'] == 'turn':
            # Circular arc
            center = np.array(seg['center'])
            radius = seg['radius']

            if seg['direction'] == 'ccw':
                # Counter-clockwise: angle increases
                angles = np.linspace(seg['start_angle'], seg['end_angle'], 100)
                omega = seg['velocity'] / radius
            else:
                # Clockwise: angle decreases
                angles = np.linspace(seg['start_angle'], seg['end_angle'], 100)
                omega = -seg['velocity'] / radius

            arc_length = abs(angles[-1] - angles[0]) * radius
            duration = arc_length / seg['velocity']

            # Include ALL angles including the final one to ensure correct final heading
            n_angles = len(angles)
            for i, angle in enumerate(angles):
                t = i * duration / (n_angles - 1) if n_angles > 1 else 0
                x = center[0] + radius * np.cos(angle)
                y = center[1] + radius * np.sin(angle)

                # Heading is tangent to circle
                if seg['direction'] == 'ccw':
                    psi = angle + np.pi/2
                else:
                    psi = angle - np.pi/2

                # At the very last point, set u2=0 for smooth transition
                u2_val = 0 if i == n_angles - 1 else omega

                trajectory_points.append({
                    't': current_time + t,
                    'x': x,
                    'y': y,
                    'psi': psi,
                    'u1': seg['velocity'],
                    'u2': u2_val
                })

            current_time += duration

    # Add final point
    if segments:
        last_seg = segments[-1]
        if last_seg['type'] == 'line':
            trajectory_points.append({
                't': current_time,
                'x': last_seg['end'][0],
                'y': last_seg['end'][1],
                'psi': None,  # Will be computed
                'u1': 0,
                'u2': 0
            })

    # Compute psi from direction of travel for line segments (where psi=None)
    # This lets the heading naturally adapt to the actual path direction
    for i in range(len(trajectory_points)):
        if trajectory_points[i]['psi'] is None:
            # Use direction to next point (or from previous if at end)
            if i < len(trajectory_points) - 1:
                dx = trajectory_points[i+1]['x'] - trajectory_points[i]['x']
                dy = trajectory_points[i+1]['y'] - trajectory_points[i]['y']
            else:
                dx = trajectory_points[i]['x'] - trajectory_points[i-1]['x']
                dy = trajectory_points[i]['y'] - trajectory_points[i-1]['y']

            if abs(dx) > 1e-10 or abs(dy) > 1e-10:
                trajectory_points[i]['psi'] = np.arctan2(dy, dx)
            else:
                # Stationary - use previous heading
                trajectory_points[i]['psi'] = trajectory_points[i-1]['psi'] if i > 0 else 0

    # Compute u2 from psi derivative for line segments (where u2=None)
    for i in range(len(trajectory_points)):
        if trajectory_points[i]['u2'] is None:
            if i < len(trajectory_points) - 1:
                dt_local = trajectory_points[i+1]['t'] - trajectory_points[i]['t']
                if dt_local > 1e-10:
                    dpsi = trajectory_points[i+1]['psi'] - trajectory_points[i]['psi']
                    trajectory_points[i]['u2'] = dpsi / dt_local
                else:
                    trajectory_points[i]['u2'] = 0
            else:
                trajectory_points[i]['u2'] = 0

    # Convert to arrays
    t = np.array([p['t'] for p in trajectory_points])
    trajectory = np.array([[p['x'], p['y'], p['psi'], p['u1'], p['u2']]
                          for p in trajectory_points])

    # Unwrap heading angle to avoid discontinuities
    trajectory[:, 2] = np.unwrap(trajectory[:, 2])

    # Resample to uniform dt
    t_uniform = np.arange(0, t[-1], dt)
    trajectory_uniform = np.zeros((len(t_uniform), 5))

    for i in range(5):
        trajectory_uniform[:, i] = np.interp(t_uniform, t, trajectory[:, i])

    # Re-unwrap after interpolation
    trajectory_uniform[:, 2] = np.unwrap(trajectory_uniform[:, 2])

    return t_uniform, trajectory_uniform


def compute_coverage_metrics(trajectory, board_width, board_height):
    """
    Compute coverage metrics for a cleaning trajectory.

    Uses the robot body dimensions from VisualizationParams - the robot
    cleans with its full body footprint.

    Args:
        trajectory: Trajectory array [x, y, psi, u1, u2]
        board_width: Width of cleaning area (m)
        board_height: Height of cleaning area (m)

    Returns:
        Dictionary with coverage metrics
    """
    vis_params = get_visualization_params()
    robot_width = vis_params.robot_width
    robot_length = vis_params.robot_length

    # Discretize board into grid
    resolution = 0.01  # 1cm grid
    grid_w = int(board_width / resolution)
    grid_h = int(board_height / resolution)
    coverage_grid = np.zeros((grid_h, grid_w), dtype=bool)

    # Robot body half-dimensions
    half_w = robot_width / 2
    half_l = robot_length / 2

    # Sample densely enough to cover all grid cells
    n_samples_w = max(10, int(robot_width / resolution) + 1)
    n_samples_l = max(10, int(robot_length / resolution) + 1)

    for i in range(len(trajectory)):
        x, y = trajectory[i, 0], trajectory[i, 1]
        psi = trajectory[i, 2]
        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)

        # Robot body covers a rectangular region aligned with heading
        # Sample points across entire robot footprint
        for along in np.linspace(-half_l, half_l, n_samples_l):
            for across in np.linspace(-half_w, half_w, n_samples_w):
                # Transform from body frame to world frame
                wx = x + along * cos_psi - across * sin_psi
                wy = y + along * sin_psi + across * cos_psi

                # Convert to grid coordinates
                gx = int((wx + board_width/2) / resolution)
                gy = int((wy + board_height/2) / resolution)

                if 0 <= gx < grid_w and 0 <= gy < grid_h:
                    coverage_grid[gy, gx] = True

    # Compute metrics
    total_cells = grid_w * grid_h
    covered_cells = np.sum(coverage_grid)
    coverage_percent = 100 * covered_cells / total_cells

    # Path length
    dx = np.diff(trajectory[:, 0])
    dy = np.diff(trajectory[:, 1])
    path_length = np.sum(np.sqrt(dx**2 + dy**2))

    return {
        'coverage_percent': coverage_percent,
        'path_length': path_length,
        'board_area': board_width * board_height,
        'grid_resolution': resolution
    }


if __name__ == "__main__":
    # Test the trajectory generator with default cleaning params
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import matplotlib.transforms as transforms

    cleaning = get_cleaning_params()
    vis_params = get_visualization_params()

    print("Generating cleaning trajectory with default params...")
    print(f"  Board: {cleaning.board_width*100:.0f} x {cleaning.board_height*100:.0f} cm")
    print(f"  Turn radius: {cleaning.turn_radius*100:.1f} cm")
    print(f"  Robot: {vis_params.robot_width*100:.1f} x {vis_params.robot_length*100:.1f} cm")

    t, traj = generate_cleaning_trajectory()

    print(f"\nTrajectory duration: {t[-1]:.1f} s")
    print(f"Trajectory points: {len(t)}")

    # Compute coverage
    metrics = compute_coverage_metrics(
        traj, cleaning.board_width, cleaning.board_height
    )
    print(f"Coverage: {metrics['coverage_percent']:.1f}%")
    print(f"Path length: {metrics['path_length']:.2f} m")

    # Check if robot body stays within bounds
    robot_half_w = vis_params.robot_width / 2
    robot_half_l = vis_params.robot_length / 2
    max_x = -np.inf
    min_x = np.inf
    max_y = -np.inf
    min_y = np.inf

    for i in range(len(traj)):
        x, y, psi = traj[i, 0], traj[i, 1], traj[i, 2]
        cos_psi, sin_psi = np.cos(psi), np.sin(psi)
        # Check all 4 corners of robot body
        for dx, dy in [(-robot_half_l, -robot_half_w), (-robot_half_l, robot_half_w),
                       (robot_half_l, -robot_half_w), (robot_half_l, robot_half_w)]:
            corner_x = x + dx * cos_psi - dy * sin_psi
            corner_y = y + dx * sin_psi + dy * cos_psi
            max_x = max(max_x, corner_x)
            min_x = min(min_x, corner_x)
            max_y = max(max_y, corner_y)
            min_y = min(min_y, corner_y)

    bw, bh = cleaning.board_width, cleaning.board_height
    print(f"\nRobot body extent:")
    print(f"  X: [{min_x*100:.1f}, {max_x*100:.1f}] cm (board: [{-bw/2*100:.1f}, {bw/2*100:.1f}] cm)")
    print(f"  Y: [{min_y*100:.1f}, {max_y*100:.1f}] cm (board: [{-bh/2*100:.1f}, {bh/2*100:.1f}] cm)")

    within_bounds = (min_x >= -bw/2 and max_x <= bw/2 and
                     min_y >= -bh/2 and max_y <= bh/2)
    print(f"  Robot stays within board: {'YES' if within_bounds else 'NO - VIOLATION!'}")

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Trajectory with robot body outline at key points
    ax1 = axes[0, 0]
    ax1.plot(traj[:, 0], traj[:, 1], 'b-', linewidth=1.5, alpha=0.7)
    ax1.plot(traj[0, 0], traj[0, 1], 'go', markersize=10, label='Start')
    ax1.plot(traj[-1, 0], traj[-1, 1], 'ro', markersize=10, label='End')

    # Draw robot body at selected points (every 5% of trajectory)
    for i in range(0, len(traj), max(1, len(traj) // 20)):
        x, y, psi = traj[i, 0], traj[i, 1], traj[i, 2]
        rect = Rectangle((-robot_half_l, -robot_half_w),
                         2*robot_half_l, 2*robot_half_w,
                         fill=False, edgecolor='gray', linewidth=0.5, alpha=0.5)
        transform = transforms.Affine2D().rotate(psi).translate(x, y) + ax1.transData
        rect.set_transform(transform)
        ax1.add_patch(rect)

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('Cleaning Trajectory with Robot Body Outline')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Add board outline
    ax1.plot([-bw/2, bw/2, bw/2, -bw/2, -bw/2],
             [-bh/2, -bh/2, bh/2, bh/2, -bh/2], 'k-', linewidth=2, label='Board')

    # Velocities
    ax2 = axes[0, 1]
    ax2.plot(t, traj[:, 3], 'b-', label='u1 (forward)')
    ax2.plot(t, traj[:, 4], 'r-', label='u2 (angular)')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity')
    ax2.set_title('Velocity Profile')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Heading
    ax3 = axes[1, 0]
    ax3.plot(t, np.degrees(traj[:, 2]), 'g-')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Heading (deg)')
    ax3.set_title('Heading Angle')
    ax3.grid(True, alpha=0.3)

    # Position vs time
    ax4 = axes[1, 1]
    ax4.plot(t, traj[:, 0], 'b-', label='x')
    ax4.plot(t, traj[:, 1], 'r-', label='y')
    ax4.axhline(y=bw/2, color='b', linestyle='--', alpha=0.5, label='x bounds')
    ax4.axhline(y=-bw/2, color='b', linestyle='--', alpha=0.5)
    ax4.axhline(y=bh/2, color='r', linestyle='--', alpha=0.5, label='y bounds')
    ax4.axhline(y=-bh/2, color='r', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Position (m)')
    ax4.set_title('Position vs Time')
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    plt.tight_layout()
    plt.savefig('cleaning_trajectory_test.png', dpi=150)
    print("\nPlot saved: cleaning_trajectory_test.png")
    plt.show()
