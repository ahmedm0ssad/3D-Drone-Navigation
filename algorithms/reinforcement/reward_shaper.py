from environment.state import DroneState3D
from environment.world import GridWorld3D


class RewardShaper:
    def __init__(self,
                 goal_reward: float = 1000.0,
                 step_penalty: float = -1.0,
                 collision_penalty: float = -100.0,
                 altitude_penalty_factor: float = 0.5,
                 distance_reward_factor: float = 2.0,
                 battery_penalty_factor: float = 0.3):
        self.goal_reward = goal_reward
        self.step_penalty = step_penalty
        self.collision_penalty = collision_penalty
        self.altitude_penalty_factor = altitude_penalty_factor
        self.distance_reward_factor = distance_reward_factor
        self.battery_penalty_factor = battery_penalty_factor

    def calculate_reward(self,
                         current_state: DroneState3D,
                         next_state: DroneState3D,
                         goal: DroneState3D,
                         world: GridWorld3D) -> float:
        if not world.is_valid_position(next_state.x, next_state.y, next_state.z):
            return self.collision_penalty

        if next_state == goal:
            return self.goal_reward
            
        current_distance = current_state.distance_to(goal)
        next_distance = next_state.distance_to(goal)
        distance_improvement = current_distance - next_distance
        distance_reward = distance_improvement * self.distance_reward_factor

        altitude_change = abs(next_state.z - current_state.z)
        altitude_penalty = -altitude_change * self.altitude_penalty_factor

        battery_penalty = (current_state.battery -
                           next_state.battery) * self.battery_penalty_factor

        return distance_reward + self.step_penalty + altitude_penalty + battery_penalty
