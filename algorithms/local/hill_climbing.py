from typing import List
import logging
from environment.state import DroneState3D
from algorithms.base import NavigationAlgorithm
from environment.exceptions import PathfindingError

logger = logging.getLogger(__name__)

class HillClimbing3D(NavigationAlgorithm):
    """Hill climbing algorithm for 3D drone navigation"""
    
    def find_path(self,
                 start: DroneState3D,
                 goal: DroneState3D) -> List[DroneState3D]:
        # try:
            current = start
            path = [current]
            
            for iteration in range(self.config.max_iterations):
                neighbors = self.world.get_valid_neighbors(current)
                if not neighbors:
                    logger.warning(f"No valid neighbors found at iteration {iteration}")
                    break
                
                neighbor_costs = [
                    (n, self._calculate_cost(n, current, goal))
                    for n in neighbors
                ]
                
                best_neighbor, best_cost = min(neighbor_costs, key=lambda x: x[1])
                current_cost = self._calculate_cost(current, current, goal)
                
                if best_cost >= current_cost:
                    logger.info("Local minimum reached")
                    break
                
                current = best_neighbor
                path.append(current)
                
                if current == goal:
                    logger.info("Goal reached successfully")
                    return path
                
            return []
            
        # except Exception as e:
        #     logger.error(f"Path finding failed: {str(e)}")
        #     raise PathfindingError(f"Hill climbing failed: {str(e)}")
