from typing import Set, List, Tuple
import numpy as np
from .state import DroneState3D
from .exceptions import WorldConfigurationError
import logging

logger = logging.getLogger(__name__)


class GridWorld3D:
    """
    Represents a 3D grid-based world for the drone navigation.
    """
    @property
    def dimensions(self) -> Tuple[int, int, int]:
        """
        Returns the dimensions of the world.

        Returns:
            A tuple of (width, height, depth)
        """
        return (self.width, self.height, self.depth)

    def __init__(self,
                 dimensions: Tuple[int, int, int],
                 obstacles: Set[Tuple[int, int, int]] = None):
        """
        Initializes the 3D grid world.

        Args:
            dimensions: A tuple representing the width, height, and depth of the world.
            obstacles: A set of (x, y, z) tuples representing the positions of obstacles in the world.
        """
        self._validate_dimensions(dimensions)
        self.width, self.height, self.depth = dimensions
        self.obstacles = obstacles or set()
        self._initialize_grid()

    def _validate_dimensions(self, dimensions: Tuple[int, int, int]) -> None:
        """
        Validates the dimensions of the 3D grid world.

        Args:
            dimensions: A tuple representing the width, height, and depth of the world.

        Raises:
            WorldConfigurationError: If the dimensions are invalid (e.g., non-positive values).
        """
        if len(dimensions) != 3:
            raise WorldConfigurationError("Dimensions must be a 3D tuple")
        if any(d <= 0 for d in dimensions):
            raise WorldConfigurationError("All dimensions must be positive")

    def _initialize_grid(self) -> None:
        """
        Initializes the 3D grid with obstacle information.
        """
        try:
            self.grid = np.zeros((self.height, self.width, self.depth))
            for x, y, z in self.obstacles:
                if self.is_within_bounds(x, y, z):
                    self.grid[y, x, z] = 1
        except Exception as e:
            logger.error(f"Failed to initialize grid: {str(e)}")
            raise WorldConfigurationError(
                f"Grid initialization failed: {str(e)}")

    def is_within_bounds(self, x: int, y: int, z: int) -> bool:
        """
        Checks if the given coordinates are within the bounds of the environment.

        Args:
            x, y, z: The coordinates to check.

        Returns:
            True if the coordinates are within the bounds, False otherwise.
        """
        return (0 <= x < self.width and
                0 <= y < self.height and
                0 <= z < self.depth)

    def is_valid_position(self, x: int, y: int, z: int) -> bool:
        """
        Checks if the given coordinates represent a valid position in the environment.

        Args:
            x, y, z: The coordinates to check.

        Returns:
            True if the position is valid, False otherwise.
        """
        return (self.is_within_bounds(x, y, z) and
                (x, y, z) not in self.obstacles)

    def get_valid_neighbors(self, state: DroneState3D) -> List[DroneState3D]:
        """
        Returns a list of valid neighboring states for the given drone state.

        Args:
            state: The current drone state.

        Returns:
            A list of valid neighboring drone states.
        """
        moves = self._get_possible_moves(state)
        return [DroneState3D(x, y, z) for x, y, z in moves
                if self.is_valid_position(x, y, z)]

    def _get_possible_moves(self, state: DroneState3D) -> List[Tuple[int, int, int]]:
        """
        Returns a list of possible moves (x, y, z) from the given drone state.

        Args:
            state: The current drone state.

        Returns:
            A list of possible move coordinates.
        """
        moves = []
        # Horizontal movements
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0),
                       (1, 1), (-1, -1), (1, -1), (-1, 1)]:
            moves.append((state.x + dx, state.y + dy, state.z))
        # Vertical and diagonal movements
        for dz in [-1, 1]:
            moves.append((state.x, state.y, state.z + dz))
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                moves.append((state.x + dx, state.y + dy, state.z + dz))
        return moves
