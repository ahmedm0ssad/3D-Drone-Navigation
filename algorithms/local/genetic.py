from typing import List, Tuple, Optional
import random
import numpy as np
from environment.state import DroneState3D
from algorithms.base import NavigationAlgorithm
from environment.exceptions import PathfindingError
import logging

logger = logging.getLogger(__name__)

class GeneticAlgorithm3D(NavigationAlgorithm):    
    def _create_individual(self, 
                         start: DroneState3D, 
                         goal: DroneState3D, 
                         max_length: int) -> List[DroneState3D]:
        path = [start]
        current = start
        
        while len(path) < max_length and current != goal:
            neighbors = self.world.get_valid_neighbors(current)
            if not neighbors:
                break
            
            weights = [1.0 / (1.0 + n.distance_to(goal)) for n in neighbors]
            total = sum(weights)
            weights = [w/total for w in weights]
            
            current = random.choices(neighbors, weights=weights)[0]
            path.append(current)
            
            if current == goal:
                break
                
        return path

    def _crossover(self, 
                  parent1: List[DroneState3D], 
                  parent2: List[DroneState3D]) -> Tuple[List[DroneState3D], List[DroneState3D]]:
        if len(parent1) < 2 or len(parent2) < 2:
            return parent1, parent2
            
        common_points = []
        for i, p1 in enumerate(parent1):
            for j, p2 in enumerate(parent2):
                if p1 == p2:
                    common_points.append((i, j))
                    
        if not common_points:
            return parent1, parent2
            
        cross_point = random.choice(common_points)
        
        child1 = parent1[:cross_point[0]] + parent2[cross_point[1]:]
        child2 = parent2[:cross_point[1]] + parent1[cross_point[0]:]
        
        return child1, child2

    def _mutate(self, path: List[DroneState3D]) -> List[DroneState3D]:
        if len(path) < 3:
            return path
            
        mutation_point = random.randint(1, len(path)-2)
        current = path[mutation_point]
        
        neighbors = self.world.get_valid_neighbors(current)
        if not neighbors:
            return path
            
        new_point = random.choice(neighbors)
        
        new_path = path[:mutation_point] + [new_point] + path[mutation_point+1:]
        
        return new_path

    def _calculate_fitness(self, 
                         path: List[DroneState3D], 
                         goal: DroneState3D) -> float:
        """Calculate fitness score for a path"""
        if not path:
            return float('inf')
            
        goal_distance = path[-1].distance_to(goal)
        length_penalty = len(path) * self.config.path_length_penalty
        
        altitude_changes = sum(abs(path[i].z - path[i-1].z) 
                             for i in range(1, len(path)))
        
        direction_changes = 0
        for i in range(1, len(path)-1):
            prev_dir = (path[i].x - path[i-1].x, path[i].y - path[i-1].y)
            next_dir = (path[i+1].x - path[i].x, path[i+1].y - path[i].y)
            if prev_dir != next_dir:
                direction_changes += 1
        
        return goal_distance + length_penalty + altitude_changes + direction_changes

    def find_path(self,
                 start: DroneState3D,
                 goal: DroneState3D) -> List[DroneState3D]:
        """Find path using genetic algorithm"""
        # try:
            # Initialize population
        population = [
            self._create_individual(start, goal, self.config.max_iterations)
            for _ in range(self.config.population_size)
        ]
        
        best_path = None
        best_fitness = float('inf')
        
        for generation in range(self.config.generations):
            fitness_scores = [
                self._calculate_fitness(path, goal)
                for path in population
            ]
            
            min_fitness_idx = fitness_scores.index(min(fitness_scores))
            if fitness_scores[min_fitness_idx] < best_fitness:
                best_fitness = fitness_scores[min_fitness_idx]
                best_path = population[min_fitness_idx]
                
                if best_path[-1] == goal:
                    logger.info(f"Goal reached at generation {generation}")
                    break
            
            parents = []
            for _ in range(self.config.population_size // 2):
                tournament = random.sample(list(enumerate(fitness_scores)), 
                                        k=min(4, len(population)))
                parent1_idx = min(tournament, key=lambda x: x[1])[0]
                
                tournament = random.sample(list(enumerate(fitness_scores)), 
                                        k=min(4, len(population)))
                parent2_idx = min(tournament, key=lambda x: x[1])[0]
                
                parents.append((population[parent1_idx], 
                                population[parent2_idx]))
            
            next_population = []
            
            sorted_population = [x for _, x in sorted(zip(fitness_scores, population), 
                                                    key=lambda pair: pair[0])]
            next_population.extend(sorted_population[:self.config.elite_size])
            
            while len(next_population) < self.config.population_size:
                parent1, parent2 = random.choice(parents)
                child1, child2 = self._crossover(parent1, parent2)
                
                if random.random() < self.config.mutation_rate:
                    child1 = self._mutate(child1)
                if random.random() < self.config.mutation_rate:
                    child2 = self._mutate(child2)
                    
                next_population.extend([child1, child2])
            
            population = next_population[:self.config.population_size]
            
            if generation % 10 == 0:
                logger.info(f"Generation {generation}: Best fitness = {best_fitness}")
        
        if best_path is None or best_path[-1] != goal:
            logger.warning("Failed to reach goal")
            return []
        
            
        return best_path
    
    
            
        # except Exception as e:
        #     logger.error(f"Genetic algorithm failed: {str(e)}")
        #     raise PathfindingError(f"Genetic algorithm failed: {str(e)}")