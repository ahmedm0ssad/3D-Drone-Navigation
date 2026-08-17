from typing import List, Tuple, Dict
from environment.state import DroneState3D
from environment.world import GridWorld3D
import numpy as np


class StateValidator:
    def __init__(self, world_dims: Tuple[int, int, int]):
        self.width, self.height, self.depth = world_dims
        
        self.POSSIBLE_MOVES = [
            (dx, dy, dz)
            for dx in [-1, 0, 1] 
            for dy in [-1, 0, 1] 
            for dz in [-1, 0, 1]
            if not (dx == 0 and dy == 0 and dz == 0)
        ]

    def is_within_bounds(self, state: DroneState3D) -> bool:
        return (0 <= state.x < self.width and
                0 <= state.y < self.height and
                0 <= state.z < self.depth)

    def clamp_to_bounds(self, state: DroneState3D) -> DroneState3D:
        x = max(0, min(state.x, self.width - 1)) # Clamp x between 0 and width-1
        y = max(0, min(state.y, self.height - 1)) # Clamp y between 0 and height-1
        z = max(0, min(state.z, self.depth - 1)) # Clamp z between 0 and depth-1
        return DroneState3D(x, y, z, state.battery)

    def get_valid_moves(self, state: DroneState3D, world: GridWorld3D) -> List[Tuple[int, int, int]]:
        valid_moves = []
        for dx, dy, dz in self.POSSIBLE_MOVES:
            # Calculate where this move would take us            
            new_x = state.x + dx
            new_y = state.y + dy
            new_z = state.z + dz
            
            if (0 <= new_x < self.width and
                0 <= new_y < self.height and
                0 <= new_z < self.depth and
                    world.is_valid_position(new_x, new_y, new_z)):
                valid_moves.append((dx, dy, dz))

        return valid_moves


class StateTracker:  
    def __init__(self, world_dims: Tuple[int, int, int]):
        self.world_dims = world_dims
        self.state_visits = np.zeros(world_dims)
        self.state_values = np.zeros(world_dims)
        self.visit_history = []
        self.validator = StateValidator(world_dims) 

    def track_state(self, state: DroneState3D, value: float):
        if not self.validator.is_within_bounds(state):
            state = self.validator.clamp_to_bounds(state)

        self.state_visits[state.x, state.y, state.z] += 1 
        self.state_values[state.x, state.y, state.z] = value 
        self.visit_history.append((state, value))

    def get_visit_statistics(self) -> Dict[str, float]:
        total_visits = np.sum(self.state_visits)
        visited_states = np.count_nonzero(self.state_visits)
        total_states = np.prod(self.world_dims)

        visited_mask = self.state_visits > 0
        avg_value = np.mean(self.state_values[visited_mask]) if np.any(
            visited_mask) else 0.0

        if total_visits > 0:
            most_visited_idx = np.unravel_index(
                np.argmax(self.state_visits), self.state_visits.shape)
            most_visited_count = self.state_visits[most_visited_idx]
        else:
            most_visited_idx = (0, 0, 0)
            most_visited_count = 0

        return {
            'total_visits': int(total_visits),
            'unique_states_visited': int(visited_states),
            'coverage_percentage': (visited_states / total_states) * 100,
            'average_visits_per_state': float(total_visits) / visited_states if visited_states > 0 else 0,
            'average_value': float(avg_value),
            'most_visited_state': {
                'coordinates': most_visited_idx,
                'visits': int(most_visited_count)
            }
        }
