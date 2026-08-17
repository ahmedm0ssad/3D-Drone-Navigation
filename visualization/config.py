from dataclasses import dataclass

@dataclass
class VisualizationConfig:
    title: str = "3D Drone Navigation"
    view_elev: float = 30
    view_azim: float = 45
    interval: int = 100
    show_path_history: bool = True
    drone_size: float = 0.3
    drone_color: str = 'darkgray'
    path_color: str = 'blue'
    building_color: str = 'lightgray'
    building_alpha: float = 0.15
    