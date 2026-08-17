# FILE: a_star_algorithm.py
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
    Represents a node in the search space for the A* algorithm.

    Attributes:
        f_score: The total cost of the node (g_score + heuristic).
        g_score: The cost from the start node to this node.
        pos: The position of the node in the 3D grid.
        parent: The parent node, used to reconstruct the path.
    """
    f_score: float
    g_score: float
    pos: Tuple[int, int, int]
    parent: Any = None

    def __lt__(self, other):
        """
        Compares two SearchNode objects based on their f_score.

        Args:
            other: The other SearchNode to compare with.

        Returns:
            True if this node's f_score is less than the other node's f_score, False otherwise.
        """
        return self.f_score < other.f_score

class AStarAlgorithm(NavigationAlgorithm):
    """
    Implements the A* algorithm for 3D drone navigation.
    """
    def __init__(self, world: GridWorld3D, eval_func: EvaluationFunction, config: NavigationConfig):
        """
        Initializes the AStarAlgorithm.

        Args:
            world: The 3D grid-based world.
            eval_func: The evaluation function to calculate the heuristic.
            config: The configuration settings for the navigation algorithm.
        """
        super().__init__(world, eval_func, config)
        self.heuristic_method = config.heuristic_method 

    def _calculate_heuristic(self, current: DroneState3D, goal: DroneState3D) -> float:
        """
        Calculates the heuristic value (estimated cost) from the current state to the goal state.

        Args:
            current: The current state of the drone.
            goal: The goal state of the drone.

        Returns:
            The heuristic value.
        """
        if self.heuristic_method == 'euclidean':
            return current.distance_to(goal, method='euclidean')
        elif self.heuristic_method == 'manhattan':
            return current.distance_to(goal, method='manhattan')
        else:
            logger.warning(f"Unknown heuristic method '{self.heuristic_method}', defaulting to Euclidean.")
            return current.distance_to(goal, method='euclidean')

    def find_path(self, start: DroneState3D, goal: DroneState3D) -> List[DroneState3D]:
        """
        Finds the optimal path from the start state to the goal state using the A* algorithm.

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
        
        g_score = {start_pos: 0}  # Cost from start to the current node
        f_score = {start_pos: self._calculate_heuristic(start, goal)}  # Estimated total cost from start to goal
        
        start_node = SearchNode(f_score[start_pos], 0, start_pos)
        open_set.put(start_node)  # Add the starting node to the priority queue
        came_from[start_pos] = start_node  # Add the starting node to the came_from dictionary

        while not open_set.empty():
            current = open_set.get()  # Get the node with the lowest f_score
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

                # Calculate movement cost including altitude penalties
                movement_cost = 1
                if neighbor_pos[2] != current_pos[2]:  # Altitude change
                    movement_cost += self.config.altitude_weight
                    
                tentative_g = g_score[current_pos] + movement_cost  # Tentative g_score for the neighbor

                if neighbor_pos not in g_score or tentative_g < g_score[neighbor_pos]:
                    # If the neighbor is not in g_score or a shorter path is found
                    g_score[neighbor_pos] = tentative_g
                    f_score[neighbor_pos] = tentative_g + self._calculate_heuristic(DroneState3D(*neighbor_pos), goal)
                    
                    neighbor_node = SearchNode(f_score[neighbor_pos], tentative_g, neighbor_pos, current)
                    open_set.put(neighbor_node)  # Add the neighbor node to the priority queue
                    came_from[neighbor_pos] = neighbor_node  # Update the came_from dictionary

        logger.warning("No path found")
        return []  # Return an empty list if no path is found