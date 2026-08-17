import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from typing import List, Set, Tuple, Optional
from environment.state import DroneState3D
from environment.world import GridWorld3D
import matplotlib.animation as animation
from scipy.interpolate import interp1d
import matplotlib.colors as mcolors

class AnimatedPathVisualizer3D:
    def __init__(self, grid_world: GridWorld3D):
        self.grid_world = grid_world
        self.fig = None
        self.ax = None
        self.drone_parts = []
        self.camera_angle = 45
        self.rotating_view = False
        self.follow_drone = False
        self.interpolated_positions = None
        self.trail_points = []
        self.trail_lines = []

    def _smooth_path(self, path: List[DroneState3D], interpolation_points: int = 5) -> np.ndarray:
        """Create smooth interpolated path using cubic spline interpolation"""
        if len(path) < 3:
            return np.array([[p.x, p.y, p.z] for p in path])

        points = np.array([[p.x, p.y, p.z] for p in path])

        # Check for NaN values and replace them with the previous valid value
        for i in range(3):
            nan_indices = np.where(np.isnan(points[:, i]))[0]
            for j in nan_indices:
                if j > 0:
                    points[j, i] = points[j-1, i]
                else:
                    points[j, i] = 0

        t = np.linspace(0, 1, len(path))
        t_new = np.linspace(0, 1, len(path) * interpolation_points)

        try:
            interpolator = interp1d(t, points.T, kind='cubic')
            smooth_path = interpolator(t_new).T
        except ValueError as e:
            if "A value" in str(e):
                # Handle values outside interpolation range
                print(f"Warning: Interpolation range exceeded. Falling back to linear interpolation.")
                interpolator = interp1d(t, points.T, kind='linear')
                smooth_path = interpolator(t_new).T
            else:
                raise e

        return smooth_path

    def _create_building_blocks(self) -> np.ndarray:
        """Convert obstacles into merged building blocks with optimization"""
        blocks = []
        current_building = []
        sorted_obstacles = sorted(self.grid_world.obstacles,
                                 key=lambda x: (x[0], x[1], x[2]))

        def merge_blocks(building):
            if not building:
                return
            x0, y0, z0 = building[0]
            z1 = building[-1][2]
            blocks.append([x0, y0, z0, x0 + 1, y0 + 1, z1 + 1])

        for x, y, z in sorted_obstacles:
            if not current_building:
                current_building = [(x, y, z)]
            elif (x, y) == (current_building[-1][0], current_building[-1][1]) and \
                 z == current_building[-1][2] + 1:
                current_building.append((x, y, z))
            else:
                merge_blocks(current_building)
                current_building = [(x, y, z)]

        merge_blocks(current_building)
        return np.array(blocks) if blocks else np.zeros((0, 6))

    def _create_environment_effects(self):
        """Add environmental effects like clouds and ground texture"""
        # Add volumetric clouds
        for _ in range(5):
            x = np.random.uniform(0, self.grid_world.width)
            y = np.random.uniform(0, self.grid_world.height)
            z = self.grid_world.depth * 0.8

            # Create layered cloud effect
            for layer in range(3):
                u = np.linspace(0, 2 * np.pi, 20)
                v = np.linspace(0, np.pi, 20)
                cloud_x = (2 - layer * 0.3) * np.outer(np.cos(u), np.sin(v)) + x
                cloud_y = (2 - layer * 0.3) * np.outer(np.sin(u), np.sin(v)) + y
                cloud_z = (0.5 - layer * 0.1) * np.outer(np.ones(np.size(u)), np.cos(v)) + z

                self.ax.plot_surface(cloud_x, cloud_y, cloud_z,
                                    color='white', alpha=0.1)

        # Add ground texture
        x = np.linspace(0, self.grid_world.width, 100)
        y = np.linspace(0, self.grid_world.height, 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X) + 0.01  # Slightly above 0 to avoid z-fighting

        # Create terrain-like texture
        terrain = np.sin(X * 0.5) * np.cos(Y * 0.5) * 0.05
        self.ax.plot_surface(X, Y, Z + terrain, alpha=0.2, cmap='terrain')

    def _create_enhanced_drone(self, position, orientation=0, size=0.3):
        """Create detailed drone model with propeller animation"""
        # Remove previous drone parts
        for part in self.drone_parts:
            if hasattr(part, 'remove'):
                part.remove()
        self.drone_parts = []

        x, y, z = position

        # Central body (flattened ellipsoid)
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 20)
        body_x = size * 0.8 * np.outer(np.cos(u), np.sin(v)) + x
        body_y = size * 0.8 * np.outer(np.sin(u), np.sin(v)) + y
        body_z = size * 0.3 * np.outer(np.ones(np.size(u)), np.cos(v)) + z

        # Add metallic effect to body
        colors = np.ones_like(body_z) * 0.8  # Base gray color
        colors = colors + np.random.random(colors.shape) * 0.2  # Add slight variation

        body = self.ax.plot_surface(body_x, body_y, body_z,
                                   facecolors=plt.cm.gray(colors),
                                   alpha=0.9)
        self.drone_parts.append(body)

        # Arms and propellers
        arm_length = size * 1.2
        rotor_size = size * 0.4
        angles = np.array([45, 135, 225, 315]) + orientation

        for i, angle in enumerate(angles):
            rad_angle = np.deg2rad(angle)

            # Carbon fiber effect for arms
            arm_x = [x, x + arm_length * np.cos(rad_angle)]
            arm_y = [y, y + arm_length * np.sin(rad_angle)]
            arm_z = [z, z]
            arm = self.ax.plot(arm_x, arm_y, arm_z,
                              color='black', linewidth=3,
                              alpha=0.8)[0]
            self.drone_parts.append(arm)

            # Animated propellers
            rotor_center_x = x + arm_length * np.cos(rad_angle)
            rotor_center_y = y + arm_length * np.sin(rad_angle)
            rotor_z = z + size * 0.1

            # Create spinning propeller effect with phase difference
            theta = np.linspace(0, 2 * np.pi, 30) + (i * np.pi / 2)
            rotor_x = rotor_center_x + rotor_size * np.cos(theta)
            rotor_y = rotor_center_y + rotor_size * np.sin(theta)
            rotor_z = np.ones_like(theta) * rotor_z

            # Alternate propeller colors
            color = 'red' if i % 2 == 0 else 'blue'
            rotor = self.ax.plot(rotor_x, rotor_y, rotor_z,
                                color=color, alpha=0.5,
                                linewidth=2)[0]
            self.drone_parts.append(rotor)

    def _update_camera(self, frame):
        """Update camera position with smooth transitions"""
        if self.rotating_view:
            self.camera_angle = (self.camera_angle + 0.5) % 360
            self.ax.view_init(elev=20, azim=self.camera_angle)
        elif self.follow_drone:
            current_pos = self.interpolated_positions[frame]

            # Calculate smooth camera position
            camera_distance = 8
            camera_height = 5

            # Get direction vector
            if frame < len(self.interpolated_positions) - 1:
                next_pos = self.interpolated_positions[frame + 1]
                direction = next_pos - current_pos
                direction = direction / np.linalg.norm(direction)
            else:
                direction = np.array([1, 0, 0])

            # Calculate camera position behind and above drone
            camera_pos = current_pos - direction * camera_distance
            camera_pos[2] += camera_height

            # Update view
            self.ax.view_init(elev=30, azim=np.rad2deg(np.arctan2(direction[1], direction[0])))
            self.ax.set_xlim(0, self.grid_world.width)
            self.ax.set_ylim(0, self.grid_world.height)
            self.ax.set_zlim(0, self.grid_world.depth)

    def _draw_enhanced_markers(self):
        """Draw enhanced start and goal markers"""
        # Start marker (green sphere with pulsing effect)
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = 0.3 * np.outer(np.cos(u), np.sin(v)) + self.start.x
        y = 0.3 * np.outer(np.sin(u), np.sin(v)) + self.start.y
        z = 0.3 * np.outer(np.ones(np.size(u)), np.cos(v)) + self.start.z

        self.ax.plot_surface(x, y, z, color='green', alpha=0.6)

        # Goal marker (red beacon with rings)
        for i in range(3):
            theta = np.linspace(0, 2 * np.pi, 50)
            radius = 0.2 + i * 0.1
            x = radius * np.cos(theta) + self.goal.x
            y = radius * np.sin(theta) + self.goal.y
            z = np.ones_like(theta) * (self.goal.z + i * 0.1)
            self.ax.plot(x, y, z, 'r-', alpha=0.5 - i * 0.1)

    def _set_enhanced_labels(self):
        """Set enhanced labels and styling"""
        self.ax.set_xlabel('X Distance (m)', fontsize=10, labelpad=10)
        self.ax.set_ylabel('Y Distance (m)', fontsize=10, labelpad=10)
        self.ax.set_zlabel('Altitude (m)', fontsize=10, labelpad=10)

        title = self.title + '\nPress R: Toggle Rotation | F: Follow Drone | V: Reset View'
        self.ax.set_title(title, pad=20, fontsize=12)

        # Style the grid
        self.ax.grid(True, alpha=0.3, linestyle='--')

    def _handle_key_events(self, event):
        """Handle keyboard events for interactive features"""
        if event.key == 'r':
            self.rotating_view = not self.rotating_view
            self.follow_drone = False
        elif event.key == 'f':
            self.follow_drone = not self.follow_drone
            self.rotating_view = False
        elif event.key == 'v':
            self.rotating_view = False
            self.follow_drone = False
            self.camera_angle = 45
            self.ax.view_init(elev=20, azim=45)

    def _init_animation(self):
        """Initialize the animation"""
        self.ax.clear()

        # Set axis limits
        self.ax.set_xlim(0, self.grid_world.width)
        self.ax.set_ylim(0, self.grid_world.height)
        self.ax.set_zlim(0, self.grid_world.depth)

        # Draw buildings
        buildings = self._create_building_blocks()
        for building in buildings:
            x0, y0, z0, x1, y1, z1 = building
            vertices = np.array([
                [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],  # bottom
                [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],  # top
                [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],  # left
                [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],  # right
                [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],  # front
                [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]   # back
            ])

            # Create building with gradient effect
            poly = Poly3DCollection(vertices, alpha=0.6)
            color = plt.cm.Blues(np.random.uniform(0.3, 0.7))
            poly.set_facecolor(color)
            self.ax.add_collection3d(poly)

        # Add environment effects
        self._create_environment_effects()

        # Draw markers
        self._draw_enhanced_markers()

        # Set labels and styling
        self._set_enhanced_labels()

        # Initialize drone at starting position
        self._create_enhanced_drone(self.interpolated_positions[0])

        # Initialize trail
        self.trail_points = []
        self.trail_lines = []

        return self.drone_parts

    def _animate(self, frame):
        """Update animation for each frame"""
        # Update drone position
        current_pos = self.interpolated_positions[frame]
        self._create_enhanced_drone(current_pos)

        # Update trail
        self.trail_points.append(current_pos)
        if len(self.trail_points) > 1:
            # Remove old trail line
            if self.trail_lines:
                self.trail_lines[0].remove()
                self.trail_lines.pop(0)

            # Create new trail with gradient color
            points = np.array(self.trail_points)
            trail_line = self.ax.plot(
                points[:, 0], points[:, 1], points[:, 2],
                color='cyan', alpha=0.5, linewidth=2)[0]
            self.trail_lines.append(trail_line)

        # Update camera
        self._update_camera(frame)

        # Return all updated artists
        return self.drone_parts + self.trail_lines

    def animate_path(self,
                    path: List[DroneState3D],
                    start: DroneState3D,
                    goal: DroneState3D,
                    title: str = "Enhanced 3D Drone Navigation",
                    config=None):
        """Create enhanced animation of the drone path"""
        self.path = path
        self.start = start
        self.goal = goal
        self.title = title

        # Use config values if provided
        if config:
            
            view_elev = config.view_elev
            view_azim = config.view_azim
            interval = config.interval
        else:
            view_elev = 20
            view_azim = 45
            interval = 50
            
        # Create figure and initialize plot
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.view_init(elev=view_elev, azim=view_azim)
        
        # Create smooth interpolated path
        self.interpolated_positions = self._smooth_path(path)
        
        # Connect event handlers
        self.fig.canvas.mpl_connect('key_press_event', self._handle_key_events)
        
        # Create animation
        anim = animation.FuncAnimation(
            self.fig,
            self._animate,
            init_func=self._init_animation,
            frames=len(self.interpolated_positions),
            interval=interval,
            blit=True
        )
        
        plt.show()
        return anim