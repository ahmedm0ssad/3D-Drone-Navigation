from typing import List, Set
import logging
from environment.state import DroneState3D
from algorithms.base import NavigationAlgorithm
from environment.exceptions import PathfindingError

logger = logging.getLogger(__name__)

class IterativeDeepeningSearch3D(NavigationAlgorithm):
    """Iterative Deepening Search (IDS) algorithm for 3D drone navigation."""
    
    def find_path(self,
                  start: DroneState3D,
                  goal: DroneState3D) -> List[DroneState3D]:
        try:
            # Initialize IDS structures
            depth = 0
            while True:
                logger.info(f"Searching at depth {depth}")
                path = self._depth_limited_dfs(start, goal, depth)
                
                # If a path is found, return it
                if path:
                    logger.info("Goal reached successfully")
                    return path
                
                # Increase depth and repeat
                depth += 1
                logger.info(f"Increasing depth to {depth}")
        
        except Exception as e:
            logger.error(f"Path finding failed: {str(e)}")
            raise PathfindingError(f"IDS failed: {str(e)}")

    def _depth_limited_dfs(self,
                           start: DroneState3D,
                           goal: DroneState3D,
                           depth_limit: int) -> List[DroneState3D]:
        """Performs a depth-limited DFS to a specific depth."""
        stack: List[List[DroneState3D]] = [[start]]
        visited: Set[DroneState3D] = set()
        
        while stack:
            current_path = stack.pop()
            current_node = current_path[-1]
            
            # If we've exceeded the depth limit, stop exploring this path
            if len(current_path) > depth_limit:
                continue
            
            # Mark the node as visited
            if current_node in visited:
                continue
            visited.add(current_node)
            
            # Check if the goal is reached
            if current_node == goal:
                return current_path
            
            # Explore valid neighbors
            neighbors = self.world.get_valid_neighbors(current_node)
            for neighbor in neighbors:
                if neighbor not in visited:
                    new_path = current_path + [neighbor]
                    stack.append(new_path)
        
        # If no path found within the depth limit, return None
        return None
