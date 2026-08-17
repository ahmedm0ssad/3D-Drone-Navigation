from typing import List, Set
import logging
from environment.state import DroneState3D
from algorithms.base import NavigationAlgorithm
from environment.exceptions import PathfindingError

logger = logging.getLogger(__name__)

class DepthFirstSearch3D(NavigationAlgorithm):
    """Depth-First Search algorithm for 3D drone navigation."""
    
    def find_path(self,
                  start: DroneState3D,
                  goal: DroneState3D) -> List[DroneState3D]:
        # try:
            # Initialize DFS structures
            stack: List[List[DroneState3D]] = [[start]]
            visited: Set[DroneState3D] = set()
            
            # Start search
            while stack:
                # Get the current path from the stack
                current_path = stack.pop()
                current_node = current_path[-1]
                
                # Mark as visited
                if current_node in visited:
                    continue
                visited.add(current_node)
                
                # Check if the goal is reached
                if current_node == goal:
                    logger.info("Goal reached successfully")
                    return current_path
                
                # Explore valid neighbors
                neighbors = self.world.get_valid_neighbors(current_node)
                for neighbor in neighbors:
                    if neighbor not in visited:
                        new_path = current_path + [neighbor]
                        stack.append(new_path)
            
            # If the stack is empty and the goal wasn't found
            logger.warning("No path found to the goal")
            return []
        #     raise PathfindingError("Goal is unreachable")
        
        # except Exception as e:
        #     logger.error(f"Path finding failed: {str(e)}")
        #     raise PathfindingError(f"DFS failed: {str(e)}")
