from typing import List, Dict
from environment.state import DroneState3D
import numpy as np
from dataclasses import dataclass


class PathMetrics:
    @staticmethod
    def calculate_metrics(path: List[DroneState3D], goal: DroneState3D) -> Dict:
        """
        Calculates various metrics for a given drone navigation path.

        Args:
            path: A list of DroneState3D objects representing the path.
            goal: The goal state to check for success.

        Returns:
            A dictionary containing the path metrics:
                - length: The number of steps in the path.
                - total_distance: The total distance traveled.
                - altitude_changes: The total change in altitude.
                - success: True if the path was successful, False otherwise.
                - average_altitude: The average altitude of the path.
                - max_altitude: The maximum altitude reached in the path.
        """
        if not path:
            return {
                'length': 0,
                'total_distance': 0,
                'altitude_changes': 0,
                'success': False,
                'average_altitude': 0,
                'max_altitude': 0
            }

        # Check if the path reaches the goal
        success = path[-1] == goal

        # Path length
        length = len(path)

        # Initialize metrics
        total_distance = 0.0
        altitude_changes = 0
        altitudes = [state.z for state in path]

        previous_state = path[0]
        for state in path[1:]:
            # Calculate Euclidean distance between consecutive states
            distance = previous_state.distance_to(state, method='euclidean')
            total_distance += distance

            # Calculate altitude changes
            altitude_changes += abs(state.z - previous_state.z)

            previous_state = state

        average_altitude = np.mean(altitudes) if altitudes else path[0].z
        max_altitude = np.max(altitudes) if altitudes else path[0].z

        return {
            'length': length,
            'total_distance': total_distance,
            'altitude_changes': altitude_changes,
            'success': success,
            'average_altitude': average_altitude,
            'max_altitude': max_altitude
        }


@dataclass
class AlgorithmMetrics:
    success_rate: float
    avg_path_length: float
    avg_execution_time: float
    avg_distance: float
    avg_altitude_changes: float
    avg_memory_usage: float


@dataclass
class RLMetrics:
    success_rate: float
    avg_reward: float
    avg_path_length: float
    avg_execution_time: float
    training_time: float
    avg_memory_usage: float
    final_epsilon: float
