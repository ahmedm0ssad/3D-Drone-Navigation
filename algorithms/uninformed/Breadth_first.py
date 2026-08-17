from typing import List, Deque, Set
from collections import deque
import logging
from environment.state import DroneState3D
from algorithms.base import NavigationAlgorithm
from environment.exceptions import PathfindingError

logger = logging.getLogger(__name__)

class BreadthFirstSearch3D(NavigationAlgorithm):
    """Breadth-First Search algorithm for 3D drone navigation."""
    
    def find_path(self,
                  start: DroneState3D,
                  goal: DroneState3D) -> List[DroneState3D]:
        # try:
            # Initialize BFS structures
            queue: Deque[List[DroneState3D]] = deque([[start]])
            visited: Set[DroneState3D] = set()
            
            # Start search
            while queue:
                # Get the current path from the queue
                current_path = queue.popleft()
                current_node = current_path[-1]
                
                # Mark as visited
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
                        queue.append(new_path)
                        visited.add(neighbor)
            
            # If the queue is empty and the goal wasn't found
            logger.warning("No path found to the goal")
            return []
        #     raise PathfindingError("Goal is unreachable")
        
        # except Exception as e:
        #     logger.error(f"Path finding failed: {str(e)}")
        #     raise PathfindingError(f"BFS failed: {str(e)}")
