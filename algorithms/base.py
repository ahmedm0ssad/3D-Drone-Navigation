from abc import ABC, abstractmethod
from typing import List, Protocol, Callable
from environment.state import DroneState3D
from environment.world import GridWorld3D
from config.settings import NavigationConfig
import logging

logger = logging.getLogger(__name__)

class EvaluationFunction(Protocol):
   def __call__(self, current: DroneState3D, goal: DroneState3D) -> float: ...

class PathFinder(ABC):
    
    @abstractmethod
    def find_path(self,
                 start: DroneState3D,
                 goal: DroneState3D) -> List[DroneState3D]:
        """Find a path from start to goal"""
        pass

class NavigationAlgorithm(PathFinder):
    
    def __init__(self,
                 world: GridWorld3D,
                 eval_func: EvaluationFunction,
                 config: NavigationConfig):
        self.world = world
        self.evaluate = eval_func
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def _calculate_cost(self,
                       state: DroneState3D,
                       current: DroneState3D,
                       goal: DroneState3D) -> float:
        base_cost = self.evaluate(state, goal)
        altitude_change = abs(state.z - current.z)
        return base_cost + (altitude_change * self.config.altitude_weight)
