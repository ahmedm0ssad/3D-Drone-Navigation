# visualization/engine_visualizer.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Set, Tuple
import matplotlib.colors as mcolors
from environment.state import DroneState3D
from environment.world import GridWorld3D
from config.settings import VisualizationConfig

class EngineVisualizer3D:
    """
    Advanced 3D visualization engine for drone navigation with realistic building rendering
    and dynamic camera movement.
    """
    def __init__(self, world: GridWorld3D, config: VisualizationConfig = VisualizationConfig()):
        self.world = world
        self.config = config
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.drone_scatter = None
        self.path_line = None
        self.buildings = None
        self._setup_plot()
        
    def _setup_plot(self):
        """Initialize the 3D plot with proper settings"""
        # Set plot limits
        self.ax.set_xlim(0, self.world.width)
        self.ax.set_ylim(0, self.world.height)
        self.ax.set_zlim(0, self.world.depth)
        
        # Set labels and title
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title(self.config.title)
        
        # Set initial view angle
        self.ax.view_init(elev=self.config.view_elev, azim=self.config.view_azim)
        
        # Add grid
        self.ax.grid(True)
        
    def _create_building_vertices(self, x: int, y: int, z: int) -> np.ndarray:
        """Create vertices for a single building block"""
        vertices = np.array([
            [[x, y, z], [x+1, y, z], [x+1, y+1, z], [x, y+1, z]],  # bottom
            [[x, y, z+1], [x+1, y, z+1], [x+1, y+1, z+1], [x, y+1, z+1]],  # top
            [[x, y, z], [x+1, y, z], [x+1, y, z+1], [x, y, z+1]],  # front
            [[x, y+1, z], [x+1, y+1, z], [x+1, y+1, z+1], [x, y+1, z+1]],  # back
            [[x, y, z], [x, y+1, z], [x, y+1, z+1], [x, y, z+1]],  # left
            [[x+1, y, z], [x+1, y+1, z], [x+1, y+1, z+1], [x+1, y, z+1]]  # right
        ])
        return vertices

    def _render_buildings(self):
        """Render buildings with realistic 3D appearance"""
        building_collection = []
        colors = []
        
        # Group connected obstacles into buildings
        visited = set()
        for x, y, z in self.world.obstacles:
            if (x, y, z) not in visited:
                building = self._get_connected_blocks(x, y, z)
                visited.update(building)
                
                # Create vertices for each block in the building
                for bx, by, bz in building:
                    vertices = self._create_building_vertices(bx, by, bz)
                    building_collection.extend(vertices)
                    
                    # Add slightly varying colors for realistic appearance
                    base_color = np.array(mcolors.to_rgb(self.config.building_color))
                    variation = np.random.uniform(-0.1, 0.1, 3)
                    color = np.clip(base_color + variation, 0, 1)
                    colors.extend([color] * 6)  # 6 faces per block
        
        if building_collection:
            buildings = Poly3DCollection(building_collection, alpha=self.config.building_alpha)
            buildings.set_facecolor(colors)
            self.ax.add_collection3d(buildings)
    
    def _get_connected_blocks(self, x: int, y: int, z: int) -> Set[Tuple[int, int, int]]:
        """Find all connected blocks starting from given coordinates"""
        connected = set()
        to_check = {(x, y, z)}
        
        while to_check:
            current = to_check.pop()
            if current not in connected and current in self.world.obstacles:
                connected.add(current)
                cx, cy, cz = current
                # Check neighboring blocks
                neighbors = [
                    (cx+1, cy, cz), (cx-1, cy, cz),
                    (cx, cy+1, cz), (cx, cy-1, cz),
                    (cx, cy, cz+1), (cx, cy, cz-1)
                ]
                for neighbor in neighbors:
                    if neighbor not in connected:
                        to_check.add(neighbor)
        
        return connected

    def animate_path(self, path: List[DroneState3D], start: DroneState3D, goal: DroneState3D):
        """Create an animated visualization of the drone's path"""
        self._render_buildings()
        
        # Plot start and goal points
        self.ax.scatter([start.x], [start.y], [start.z], color='green', s=100, label='Start')
        self.ax.scatter([goal.x], [goal.y], [goal.z], color='red', s=100, label='Goal')
        
        # Initialize drone position
        self.drone_scatter = self.ax.scatter([], [], [], 
                                           color=self.config.drone_color,
                                           s=100*self.config.drone_size)
        
        # Initialize path line
        path_coords = np.array([[p.x, p.y, p.z] for p in path])
        self.path_line, = self.ax.plot([], [], [], 
                                     color=self.config.path_color,
                                     linewidth=2,
                                     linestyle='--')
        
        def update(frame):
            # Update drone position
            self.drone_scatter._offsets3d = ([path[frame].x],
                                           [path[frame].y],
                                           [path[frame].z])
            
            # Update path line
            if self.config.show_path_history:
                self.path_line.set_data(path_coords[:frame+1, 0],
                                      path_coords[:frame+1, 1])
                self.path_line.set_3d_properties(path_coords[:frame+1, 2])
            
            # Rotate view for dynamic effect
            self.ax.view_init(elev=self.config.view_elev,
                            azim=self.config.view_azim + frame/2)
            
            return self.drone_scatter, self.path_line

        anim = FuncAnimation(self.fig,
                           update,
                           frames=len(path),
                           interval=self.config.interval,
                           blit=True)
        
        self.ax.legend()
        plt.show()
        
    def plot_metrics(self, metrics_data: dict):
        """Plot performance metrics in a separate figure"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Navigation Performance Metrics')
        
        # Plot path length
        axes[0, 0].plot(metrics_data['path_lengths'])
        axes[0, 0].set_title('Path Length over Episodes')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Length')
        
        # Plot total distance
        axes[0, 1].plot(metrics_data['distances'])
        axes[0, 1].set_title('Total Distance over Episodes')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Distance')
        
        # Plot altitude changes
        axes[1, 0].plot(metrics_data['altitude_changes'])
        axes[1, 0].set_title('Altitude Changes over Episodes')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Changes')
        
        # Plot success rate
        axes[1, 1].plot(metrics_data['success_rates'])
        axes[1, 1].set_title('Success Rate over Episodes')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Success Rate')
        
        plt.tight_layout()
        plt.show()