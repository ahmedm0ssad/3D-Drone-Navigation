from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class NavigationConfig:
    """Configuration for navigation algorithms"""
    max_iterations: int = field(default=1000)
    altitude_weight: float = field(default=1.5)
    initial_temperature: float = field(default=50.0)
    cooling_rate: float = field(default=0.95)
    population_size: int = field(default=100)
    generations: int = field(default=50)
    mutation_rate: float = field(default=0.1)
    elite_size: int = field(default=10)
    path_length_penalty: float = field(default=0.1)
    heuristic_method: str = field(default='euclidean')
    num_runs: int = field(default=10)

    def __post_init__(self):
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if not 0 < self.cooling_rate < 1:
            raise ValueError("cooling_rate must be between 0 and 1")
        if self.heuristic_method not in ['euclidean', 'manhattan']:
            raise ValueError(
                "heuristic_method must be 'euclidean' or 'manhattan'")


@dataclass
class WorldConfig:
    """Configuration for world generation"""
    dimensions: Tuple[int, int, int] = field(default=(32, 32, 10))
    min_building_size: Tuple[int, int] = field(default=(2, 2))
    max_building_size: Tuple[int, int] = field(default=(4, 4))
    min_building_height: int = field(default=4)
    max_building_height: int = field(default=9)
    obstacle_density: float = field(default=0.3)
    seed: int = field(default=400)

    def __post_init__(self):
        if any(d <= 0 for d in self.dimensions):
            raise ValueError("All dimensions must be positive")
        if not 0 <= self.obstacle_density <= 1:
            raise ValueError("obstacle_density must be between 0 and 1")


@dataclass
class VisualizationConfig:
    """Configuration for visualization"""
    title: str = field(default="3D Drone Navigation")
    view_elev: float = field(default=30)
    view_azim: float = field(default=45)
    interval: int = field(default=100)
    show_path_history: bool = field(default=True)
    drone_size: float = field(default=0.3)
    drone_color: str = field(default='darkgray')
    path_color: str = field(default='blue')
    building_color: str = field(default='lightgray')
    building_alpha: float = field(default=0.15)


@dataclass
class RLConfig:
    """Configuration for reinforcement learning"""
    episodes: int = field(default=1000)
    learning_rate: float = field(default=0.2)
    discount_factor: float = field(default=0.95)
    initial_epsilon: float = field(default=0.1)
    checkpoint_interval: int = field(default=100)
    goal_reward: float = field(default=1000.0)
    step_penalty: float = field(default=-1.0)
    collision_penalty: float = field(default=-100.0)
    altitude_penalty_factor: float = field(default=0.5)
    distance_reward_factor: float = field(default=2.0)
    battery_penalty_factor: float = field(default=0.3)
