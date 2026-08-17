from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class DroneState3D:
    """
    Represents the state of a drone in 3D space.

    Attributes:
        x, y, z: Position coordinates
        battery: Remaining battery percentage
    """
    x: int
    y: int
    z: int
    battery: float = 100.0

    def get_position(self) -> Tuple[int, int, int]:
        """Returns the current position of the drone as a tuple."""
        return (self.x, self.y, self.z)

    def distance_to(self, other: 'DroneState3D', method: str = 'euclidean') -> float:
        """
        Calculates the distance between the current drone state and another state.

        Args:
            other: The other drone state to calculate the distance to.
            method: The distance calculation method, either 'euclidean' or 'manhattan'.

        Returns:
            The distance between the current drone state and the other state.
        """
        current_pos = np.array(self.get_position())
        other_pos = np.array(other.get_position())

        if method == 'manhattan':
            distance = np.sum(np.abs(current_pos - other_pos))
        elif method == 'euclidean':
            distance = np.linalg.norm(current_pos - other_pos)
        else:
            raise ValueError(
                f"Unsupported distance method '{method}'. Choose 'euclidean' or 'manhattan'.")
        return distance

    def __eq__(self, other: object) -> bool:
        """
        Compares two drone states for equality.

        Args:
            other: The other object to compare with.

        Returns:
            True if the two drone states are equal, False otherwise.
        """
        if not isinstance(other, DroneState3D):
            return NotImplemented

        return (self.get_position() == other.get_position())

    def __hash__(self) -> int:
        """
            Returns a hash value for the drone state.
            """
        return hash(self.get_position())
