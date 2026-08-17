# FILE: uniform_cost_search.py
from typing import List, Tuple, Any
from queue import PriorityQueue
from dataclasses import dataclass
from functools import total_ordering
import logging
from algorithms.base import NavigationAlgorithm
from environment.state import DroneState3D
from environment.world import GridWorld3D
from algorithms.base import EvaluationFunction
from config.settings import NavigationConfig

logger = logging.getLogger(__name__)

@total_ordering
@dataclass
class SearchNode:
    """
    Represents a node in the search space for the UCS algorithm.

    Attributes:
        cost: The cost to reach this node from the start node.
        pos: The position of the node in the 3D grid.
        parent: The parent node, used to reconstruct the path.
    """
    cost: float
    pos: Tuple[int, int, int]
    parent: Any = None

    def __lt__(self, other):
        """
        Compares two SearchNode objects based on their cost.

        Args:
            other: The other SearchNode to compare with.

        Returns:
            True if this node's cost is less than the other node's cost, False otherwise.
        """
        return self.cost < other.cost

class UCSAlgorithm(NavigationAlgorithm):
    """
    Implements the Uniform Cost Search algorithm for 3D drone navigation.
    """
    def __init__(self, world: GridWorld3D, eval_func: EvaluationFunction, config: NavigationConfig):
        """
        Initializes the UCSAlgorithm.

        Args:
            world: The 3D grid-based world.
            eval_func: The evaluation function (not used in UCS).
            config: The configuration settings for the navigation algorithm.
        """
        super().__init__(world, eval_func, config)

    def find_path(self, start: DroneState3D, goal: DroneState3D) -> List[DroneState3D]:
        """
        Finds the optimal path from the start state to the goal state using the UCS algorithm.

        Args:
            start: The starting state of the drone.
            goal: The goal state of the drone.

        Returns:
            A list of DroneState3D objects representing the path from start to goal.
        """
        open_set = PriorityQueue()  # Priority queue to store nodes to be explored
        closed_set = set()  # Set to store nodes that have already been explored
        came_from = {}  # Dictionary to keep track of the path
        
        start_pos = start.get_position()
        goal_pos = goal.get_position()
        
        cost = {start_pos: 0}  # Cost from start to the current node
        
        start_node = SearchNode(cost[start_pos], start_pos)
        open_set.put(start_node)  # Add the starting node to the priority queue
        came_from[start_pos] = start_node  # Add the starting node to the came_from dictionary

        while not open_set.empty():
            current = open_set.get()  # Get the node with the lowest cost
            current_pos = current.pos
            
            if current_pos in closed_set:
                continue  # Skip if the node has already been processed
                
            closed_set.add(current_pos)  # Mark the node as processed
            
            if DroneState3D(*current_pos) == goal:
                # If the goal is reached, reconstruct the path
                path = []
                while current:
                    path.append(DroneState3D(*current.pos))
                    current = current.parent
                return list(reversed(path))  # Return the path in the correct order

            # Get valid neighbors considering obstacles
            current_state = DroneState3D(*current_pos)
            for neighbor in self.world.get_valid_neighbors(current_state):
                neighbor_pos = neighbor.get_position()
                
                if neighbor_pos in closed_set:
                    continue  # Skip if the neighbor has already been processed

                movement_cost = 1
                if neighbor_pos[2] != current_pos[2]:  # Altitude change
                    movement_cost += self.config.altitude_weight
                    
                tentative_cost = cost[current_pos] + movement_cost  # Tentative cost for the neighbor

                if neighbor_pos not in cost or tentative_cost < cost[neighbor_pos]:
                    # If the neighbor is not in cost or a lower cost is found
                    cost[neighbor_pos] = tentative_cost
                    
                    neighbor_node = SearchNode(tentative_cost, neighbor_pos, current)
                    open_set.put(neighbor_node)  # Add the neighbor node to the priority queue
                    came_from[neighbor_pos] = neighbor_node  # Update the came_from dictionary

        logger.warning("No path found")
        return []  # Return an empty list if no path is found