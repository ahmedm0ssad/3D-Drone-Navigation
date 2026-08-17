from typing import List
import math
import random
from environment.state import DroneState3D
from algorithms.base import NavigationAlgorithm

class SimulatedAnnealing3D(NavigationAlgorithm):
    def _acceptance_probability(self, 
                                old_cost: float, 
                                new_cost: float, 
                                temperature: float) -> float:
        if new_cost < old_cost:
            return 1.0
        return math.exp((old_cost - new_cost) / temperature)
    
    def find_path(self, 
                start: DroneState3D, 
                goal: DroneState3D) -> List[DroneState3D]:
        current = start
        path = [current]
        temperature = self.config.initial_temperature
        current_cost = self._calculate_cost(current, current, goal)
        
        for _ in range(self.config.max_iterations):
            temperature *= self.config.cooling_rate
            
            neighbors = self.world.get_valid_neighbors(current)
            if not neighbors:
                break
            
            neighbor = random.choice(neighbors)
            neighbor_cost = self._calculate_cost(neighbor, current, goal)
            
            if (self._acceptance_probability(current_cost, 
                                            neighbor_cost, 
                                            temperature) > random.random()):
                current = neighbor
                current_cost = neighbor_cost
                path.append(current)
            
            if current == goal:
                return path
        
        return []