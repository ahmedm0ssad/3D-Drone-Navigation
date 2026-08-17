import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpl_toolkits.mplot3d as plt3d
import numpy as np
from typing import List, Set, Tuple
from environment.state import DroneState3D
from environment.world import GridWorld3D
import matplotlib.animation as animation

class SimpleAnimatedPathVisualizer3D:
    def __init__(self, grid_world: GridWorld3D):
        self.grid_world = grid_world
        self.fig = None
        self.ax = None
        self.drone_parts = []
        
    def _create_building_blocks(self) -> np.ndarray:
        """Convert obstacles into block format for visualization"""
        blocks = []
        current_building = []
        sorted_obstacles = sorted(self.grid_world.obstacles)
        
        for x, y, z in sorted_obstacles:
            if not current_building:
                current_building = [(x, y, z)]
            elif (x, y) == (current_building[-1][0], current_building[-1][1]):
                current_building.append((x, y, z))
            else:
                if len(current_building) > 0:
                    x0, y0, z0 = current_building[0]
                    z1 = current_building[-1][2]
                    blocks.append([x0, y0, z0, x0+1, y0+1, z1+1])
                current_building = [(x, y, z)]
                
        if current_building:
            x0, y0, z0 = current_building[0]
            z1 = current_building[-1][2]
            blocks.append([x0, y0, z0, x0+1, y0+1, z1+1])
            
        return np.array(blocks) if blocks else np.zeros((0, 6))

    def draw_block_list(self, ax, blocks, color='lightgray', alpha=0.15):
        """Draw blocks representing buildings"""
        if len(blocks) == 0:
            return
            
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                      [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype='float')
        f = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
                      [3, 0, 4, 7], [0, 1, 2, 3], [4, 5, 6, 7]])
                      
        n = blocks.shape[0]
        d = blocks[:, 3:6] - blocks[:, :3]
        vl = np.zeros((8 * n, 3))
        fl = np.zeros((6 * n, 4), dtype='int64')
        
        for k in range(n):
            vl[k * 8:(k + 1) * 8, :] = v * d[k] + blocks[k, :3]
            fl[k * 6:(k + 1) * 6, :] = f + k * 8
            
        pc = Poly3DCollection(vl[fl], alpha=alpha, linewidths=1, edgecolors='k')
        pc.set_facecolor(color)
        ax.add_collection3d(pc)

    def draw_realistic_drone(self, ax, position, orientation=0, size=0.3):
        """Draw a more realistic quadcopter drone"""
        # Remove previous drone parts
        for part in self.drone_parts:
            if isinstance(part, plt3d.art3d.Poly3DCollection):
                part.remove()
            else:
                part.remove()
        self.drone_parts = []

        x, y, z = position
        
        # Central body (flattened sphere)
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        body_x = size * 0.8 * np.outer(np.cos(u), np.sin(v)) + x
        body_y = size * 0.8 * np.outer(np.sin(u), np.sin(v)) + y
        body_z = size * 0.4 * np.outer(np.ones(np.size(u)), np.cos(v)) + z
        body = ax.plot_surface(body_x, body_y, body_z, color='darkgray', alpha=0.8)
        self.drone_parts.append(body)

        # Arms and rotors
        arm_length = size * 1.2
        rotor_size = size * 0.3
        angles = np.array([45, 135, 225, 315]) + orientation  # Angles for arms
        
        for angle in angles:
            rad_angle = np.deg2rad(angle)
            # Arm
            arm_x = [x, x + arm_length * np.cos(rad_angle)]
            arm_y = [y, y + arm_length * np.sin(rad_angle)]
            arm_z = [z, z]
            arm = ax.plot(arm_x, arm_y, arm_z, color='black', linewidth=2)[0]
            self.drone_parts.append(arm)
            
            # Rotor
            rotor_center_x = x + arm_length * np.cos(rad_angle)
            rotor_center_y = y + arm_length * np.sin(rad_angle)
            rotor_z = z + size * 0.1
            
            # Create spinning rotor effect
            theta = np.linspace(0, 2*np.pi, 20)
            rotor_x = rotor_center_x + rotor_size * np.cos(theta)
            rotor_y = rotor_center_y + rotor_size * np.sin(theta)
            rotor_z = np.ones_like(theta) * rotor_z
            rotor = ax.plot(rotor_x, rotor_y, rotor_z, 'b-', alpha=0.5)[0]
            self.drone_parts.append(rotor)

    def set_axes_equal(self, ax):
        """Set 3D plot axes to equal scale"""
        limits = np.array([
            ax.get_xlim3d(),
            ax.get_ylim3d(),
            ax.get_zlim3d()
        ])
        
        origin = np.mean(limits, axis=1)
        radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))
        
        for dim in range(3):
            ax.set_xlim3d([origin[0] - radius, origin[0] + radius])
            ax.set_ylim3d([origin[1] - radius, origin[1] + radius])
            ax.set_zlim3d([origin[2] - radius, origin[2] + radius])

    def make_transparent(self, ax):
        """Make plot background transparent"""
        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.xaxis._axinfo["grid"]['color'] = (1,1,1,0)
        ax.yaxis._axinfo["grid"]['color'] = (1,1,1,0)
        ax.zaxis._axinfo["grid"]['color'] = (1,1,1,0)

    def _init_animation(self):
        """Initialize the animation"""
        self.ax.cla()
        blocks = self._create_building_blocks()
        self.draw_block_list(self.ax, blocks)
        
        # Draw full path as a reference line
        points = np.array([[state.x, state.y, state.z] for state in self.path])
        self.ax.plot(points[:, 0], points[:, 1], points[:, 2], 'r--', alpha=0.3)
        
        # Plot start and goal positions
        self.ax.scatter([self.start.x], [self.start.y], [self.start.z], 
                       color='green', marker='o', s=100, label='Start')
        self.ax.scatter([self.goal.x], [self.goal.y], [self.goal.z], 
                       color='red', marker='*', s=200, label='Goal')
        
        # Set labels and limits
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z (Altitude)')
        self.ax.set_title(self.title)
        
        self.ax.set_xlim(0, self.grid_world.width)
        self.ax.set_ylim(0, self.grid_world.height)
        self.ax.set_zlim(0, self.grid_world.depth)
        
        self.make_transparent(self.ax)
        self.set_axes_equal(self.ax)
        return []

    def _animate(self, frame):
        """Update function for animation"""
        current_pos = self.path[frame]
        
        # Calculate orientation based on movement direction
        if frame > 0:
            prev_pos = self.path[frame - 1]
            dx = current_pos.x - prev_pos.x
            dy = current_pos.y - prev_pos.y
            orientation = np.rad2deg(np.arctan2(dy, dx))
        else:
            orientation = 0
            
        # Draw current position of drone with calculated orientation
        self.draw_realistic_drone(self.ax, 
                                [current_pos.x, current_pos.y, current_pos.z],
                                orientation)
        
        # Draw traversed path
        if frame > 0:
            points = np.array([[state.x, state.y, state.z] for state in self.path[:frame+1]])
            self.ax.plot(points[-2:, 0], points[-2:, 1], points[-2:, 2], 
                        'b-', linewidth=2, alpha=0.6)
        
        return []

    def animate_path(self, 
                    path: List[DroneState3D],
                    start: DroneState3D,
                    goal: DroneState3D,
                    title: str = "3D Drone Navigation Path",
                    view_elev: float = 20,
                    view_azim: float = 45,
                    interval: int = 50):  # Reduced interval for smoother animation
        """
        Create an animation of the drone moving along the path
        """
        self.path = path
        self.start = start
        self.goal = goal
        self.title = title
        
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.view_init(elev=view_elev, azim=view_azim)
        
        anim = animation.FuncAnimation(self.fig, 
                                     self._animate,
                                     init_func=self._init_animation,
                                     frames=len(path),
                                     interval=interval,
                                     blit=True)
        
        plt.legend()
        plt.show()
        
        return anim