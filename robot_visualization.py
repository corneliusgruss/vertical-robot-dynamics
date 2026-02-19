"""
Shared robot visualization module for WIPER demos.

Provides consistent robot rendering for both figure-8 and cleaning trajectory
animations. Robot appearance matches the physical WIPER robot design.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrow, Polygon
from matplotlib.collections import PatchCollection
from parameters import get_visualization_params


# Robot colors (from centralized VisualizationParams)
_vis = get_visualization_params()
ROBOT_BODY_COLOR = _vis.robot_body_color
ROBOT_BORDER_COLOR = _vis.robot_border_color
ROBOT_ARROW_COLOR = _vis.robot_arrow_color


class WiperRobotVisualizer:
    """
    Visualizer for WIPER robot animations.

    Handles robot rendering, trajectory display, and animation creation
    with consistent styling across different demos.
    """

    def __init__(self, params, vis_params):
        """
        Initialize visualizer with robot parameters.

        Args:
            params: Robot physical parameters (from get_default_params())
            vis_params: Visualization parameters (from get_visualization_params())
        """
        self.params = params
        self.vis_params = vis_params

        # Robot dimensions (can be overridden)
        self.robot_length = vis_params.robot_length  # Along heading direction
        self.robot_width = vis_params.robot_width    # Perpendicular to heading
        self.wheel_length = vis_params.wheel_length
        self.wheel_width = vis_params.wheel_width

    def set_robot_dimensions(self, length, width, wheel_length=None, wheel_width=None):
        """Update robot dimensions (call before creating animation)."""
        self.robot_length = length
        self.robot_width = width
        if wheel_length:
            self.wheel_length = wheel_length
        if wheel_width:
            self.wheel_width = wheel_width

    def get_robot_clearance(self):
        """Get minimum clearance from walls for robot center."""
        # Robot center (wheel axle) should stay this far from walls
        return max(self.robot_length, self.robot_width) / 2 + 0.01

    def _create_robot_patches(self):
        """Create matplotlib patches for robot visualization."""
        L = self.robot_length
        W = self.robot_width

        # Main body with slight rounded corners
        # Position at body-frame origin, will be transformed in update
        body = FancyBboxPatch(
            (-L/2, -W/2), L, W,
            boxstyle="round,pad=0,rounding_size=0.012",
            facecolor=ROBOT_BODY_COLOR,
            edgecolor=ROBOT_BORDER_COLOR,
            linewidth=2.5,
            zorder=5
        )

        # Direction arrow: rectangle shaft + triangle head
        # Arrow shaft (rectangle)
        arrow_shaft = Rectangle(
            (0, 0), L * 0.5, W * 0.12,  # Will be positioned in update
            facecolor=ROBOT_ARROW_COLOR,
            edgecolor=ROBOT_ARROW_COLOR,
            linewidth=1,
            zorder=6
        )

        # Arrow head (triangle)
        arrow_head = Polygon(
            [(0, 0), (0, 0), (0, 0)],  # Will be updated
            facecolor=ROBOT_ARROW_COLOR,
            edgecolor=ROBOT_ARROW_COLOR,
            linewidth=1,
            zorder=6
        )

        return [body, arrow_shaft, arrow_head]

    def _update_robot_patches(self, patches, x, y, psi):
        """Update robot patch positions and orientations."""
        import matplotlib.transforms as mtransforms

        body, arrow_shaft, arrow_head = patches

        L = self.robot_length
        W = self.robot_width

        cos_psi = np.cos(psi)
        sin_psi = np.sin(psi)

        def transform_point(px, py):
            """Transform point from body frame to world frame."""
            return (
                x + px * cos_psi - py * sin_psi,
                y + px * sin_psi + py * cos_psi
            )

        # Body - use full affine transform (rotate then translate)
        trans = (mtransforms.Affine2D()
                 .rotate(psi)
                 .translate(x, y)
                 + body.axes.transData)
        body.set_transform(trans)

        # Arrow shaft (rectangle) - positioned in center of body
        shaft_length = L * 0.55
        shaft_width = W * 0.2
        shaft_start_x = -L * 0.35  # Start slightly behind center
        shaft_bl = transform_point(shaft_start_x, -shaft_width/2)
        arrow_shaft.set_xy(shaft_bl)
        arrow_shaft.set_angle(np.degrees(psi))
        arrow_shaft.set_width(shaft_length)
        arrow_shaft.set_height(shaft_width)

        # Arrow head (triangle) - at end of shaft
        head_base = shaft_start_x + 0.04
        head_length = L * 0.4
        head_width = W * 0.4

        # Arrow head vertices in body frame
        arrow_pts_body = [
            (head_base, -head_width/2),              # Back left
            (head_base + head_length, 0),            # Tip
            (head_base, head_width/2),               # Back right
        ]
        arrow_pts_world = [transform_point(px, py) for px, py in arrow_pts_body]
        arrow_head.set_xy(arrow_pts_world)