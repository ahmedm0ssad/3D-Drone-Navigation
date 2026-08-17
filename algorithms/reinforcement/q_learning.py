from typing import List, Tuple
from environment.state import DroneState3D
from environment.world import GridWorld3D
from algorithms.reinforcement.q_learning_analyzer import QLearningAnalyzer
from algorithms.reinforcement.reward_shaper import RewardShaper
from algorithms.reinforcement.q_checkpointer import QCheckpointer
from algorithms.reinforcement.state_tracker import StateTracker, StateValidator
from algorithms.reinforcement.policy_analyzer import PolicyAnalyzer
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class QLearning:
    def __init__(self,
                 world: GridWorld3D,
                 learning_rate: float = 0.2,
                 discount_factor: float = 0.95,
                 epsilon: float = 0.1,
                 checkpoint_interval: int = 100,
                 goal_reward: float = 1000.0,
                 step_penalty: float = -1.0,
                 collision_penalty: float = -100.0,
                 altitude_penalty_factor: float = 0.5,
                 distance_reward_factor: float = 2.0,
                 battery_penalty_factor: float = 0.3):
        self.world = world
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.q_table = {}

        self.reward_shaper = RewardShaper(
            goal_reward=goal_reward,
            step_penalty=step_penalty,
            collision_penalty=collision_penalty,
            altitude_penalty_factor=altitude_penalty_factor,
            distance_reward_factor=distance_reward_factor,
            battery_penalty_factor=battery_penalty_factor
        )

        self.analyzer = QLearningAnalyzer()

        self.policy_analyzer = PolicyAnalyzer()
        self.policy_analyzer.world_size = world.width * world.height * world.depth

        self.state_validator = StateValidator(
            (world.width, world.height, world.depth))
        self.state_tracker = StateTracker(
            (world.width, world.height, world.depth))
        self.checkpointer = QCheckpointer()
        self.checkpoint_interval = checkpoint_interval

        self._initialize_q_table()

        # Add action descriptions
        self.action_descriptions = {
            (-1, -1, -1): "Diagonal Down-Back-Left",
            (-1, -1, 0): "Back-Left",
            (-1, -1, 1): "Diagonal Up-Back-Left",
            (-1, 0, -1): "Down-Back",
            (-1, 0, 0): "Back",
            (-1, 0, 1): "Up-Back",
            (-1, 1, -1): "Diagonal Down-Back-Right",
            (-1, 1, 0): "Back-Right",
            (-1, 1, 1): "Diagonal Up-Back-Right",
            (0, -1, -1): "Diagonal Down-Left",
            (0, -1, 0): "Left",
            (0, -1, 1): "Diagonal Up-Left",
            (0, 0, -1): "Down",
            (0, 0, 1): "Up",
            (0, 1, -1): "Diagonal Down-Right",
            (0, 1, 0): "Right",
            (0, 1, 1): "Diagonal Up-Right",
            (1, -1, -1): "Diagonal Down-Forward-Left",
            (1, -1, 0): "Forward-Left",
            (1, -1, 1): "Diagonal Up-Forward-Left",
            (1, 0, -1): "Down-Forward",
            (1, 0, 0): "Forward",
            (1, 0, 1): "Up-Forward",
            (1, 1, -1): "Diagonal Down-Forward-Right",
            (1, 1, 0): "Forward-Right",
            (1, 1, 1): "Diagonal Up-Forward-Right"
        }

    def _initialize_q_table(self):
        logger.info("Initializing Q-table...")
        valid_states = set()

        battery_levels = [100.0, 75.0, 50.0, 25.0]
        for x in range(self.world.width):
            for y in range(self.world.height):
                for z in range(self.world.depth):
                    if self.world.is_valid_position(x, y, z):
                        for battery in battery_levels:
                            state = DroneState3D(x, y, z, battery=battery)
                            valid_states.add(state)

        for state in valid_states:
            possible_actions = self._get_possible_actions(state)
            if possible_actions:
                self.q_table[state] = {
                    action: 0.0 for action in possible_actions
                }

    def _get_battery_cost(self, action: Tuple[int, int, int]) -> float:
        return abs(action[0]) + abs(action[1]) + abs(action[2])

    def _get_next_state(self, current_state: DroneState3D,
                        action: Tuple[int, int, int]) -> DroneState3D:
        battery_cost = self._get_battery_cost(action)
        new_battery = current_state.battery - battery_cost

        if new_battery <= 0:
            return None

        return DroneState3D(
            current_state.x + action[0],
            current_state.y + action[1],
            current_state.z + action[2],
            battery=new_battery
        )

    def _get_possible_actions(self, state: DroneState3D) -> List[Tuple[int, int, int]]:
        basic_moves = self.state_validator.get_valid_moves(state, self.world)
        return [move for move in basic_moves
                if self._get_battery_cost(move) < state.battery]

    def _choose_action(self, state: DroneState3D) -> Optional[Tuple[int, int, int]]:
        possible_actions = self._get_possible_actions(state)

        if not possible_actions:
            logger.warning(f"No valid actions available from state {state}")
            return None

        if np.random.random() < self.epsilon:  # Explore
            return possible_actions[np.random.randint(0, len(possible_actions))]
        else:  # Exploit
            state_actions = self.q_table.get(state, {})
            if not state_actions:
                return None
            return max(state_actions.items(), key=lambda x: x[1])[0]

    def learn(self, current_state: DroneState3D, action: Tuple[int, int, int],
              reward: float, next_state: DroneState3D) -> None:
        if current_state not in self.q_table or action not in self.q_table[current_state]:
            logger.warning("Invalid state-action pair in learn() call")
            return

        if next_state not in self.q_table or not self.q_table[next_state]:
            max_next_q = 0
        else:
            max_next_q = max(self.q_table[next_state].values())

        current_q = self.q_table[current_state][action]
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        self.q_table[current_state][action] = new_q

    def train(self, start: DroneState3D, goal: DroneState3D,
              episodes: int = 1000, max_steps: int = 200) -> List[float]:
        logger.info(f"Starting training for {episodes} episodes...")
        episode_rewards = []

        for episode in range(episodes):
            current_state = start
            total_reward = 0
            steps = 0

            print(f"\nEpisode {episode}:")
            print("Starting position:", current_state.get_position())

            while steps < max_steps:
                # Safety check for current state
                if current_state not in self.q_table:
                    possible_actions = self._get_possible_actions(
                        current_state)
                    if possible_actions:
                        self.q_table[current_state] = {
                            action: 0.0 for action in possible_actions
                        }
                    else:
                        logger.warning(
                            f"No valid actions available at episode {episode}")
                        break

                # Choose and validate action
                action = self._choose_action(current_state)
                if action is None:
                    logger.warning(
                        f"No valid action found at episode {episode}")
                    break

                next_state = self._get_next_state(current_state, action)
                if next_state is None:
                    logger.warning(f"Battery depletion at episode {episode}")
                    break

                if next_state not in self.q_table:
                    possible_actions = self._get_possible_actions(next_state)
                    if possible_actions:
                        self.q_table[next_state] = {
                            action: 0.0 for action in possible_actions
                        }

                reward = self.reward_shaper.calculate_reward(
                    current_state, next_state, goal, self.world)
                total_reward += reward

                self.learn(current_state, action, reward, next_state)

                self.state_tracker.track_state(
                    current_state,
                    max(self.q_table[current_state].values())
                )

                # Print step description
                print(f"Step {steps + 1}: {self.action_descriptions[action]} "
                      f"-> New position: {next_state.get_position() if next_state else 'Invalid'} "
                      f"(Battery: {next_state.battery if next_state else 'Depleted'}%)")

                current_state = next_state
                steps += 1

                if current_state == goal:
                    print("Goal reached!")
                    break

            self.analyzer.record_episode(
                total_reward, steps, self.q_table, self.epsilon)
            self.policy_analyzer.analyze_policy(self.q_table)
            episode_rewards.append(total_reward)

            if episode % self.checkpoint_interval == 0:
                metrics = {
                    'episode': episode,
                    'total_reward': total_reward,
                    'steps': steps,
                    'epsilon': self.epsilon,
                    'average_q_value': np.mean([max(actions.values())
                                                for actions in self.q_table.values()])
                }
                self.checkpointer.save_checkpoint(
                    self.q_table, episode, metrics)

            self.epsilon = max(0.01, self.epsilon * 0.995)

            if episode % 10 == 0:
                logger.info(
                    f"Episode {episode}: Total Reward = {total_reward:.2f}, Steps = {steps}")

            print(f"Episode ended after {steps} steps. Total reward: {total_reward:.2f}")

        logger.info("Training completed")
        return episode_rewards

    def get_best_path(self, start: DroneState3D, goal: DroneState3D,
                      max_steps: int = 200) -> List[DroneState3D]:
        path = [start]
        current_state = start

        for _ in range(max_steps):
            if current_state == goal:
                break

            if current_state not in self.q_table or not self.q_table[current_state]:
                break

            possible_actions = self._get_possible_actions(current_state)
            if not possible_actions:
                break

            state_actions = {action: self.q_table[current_state][action]
                             for action in possible_actions}
            if not state_actions:
                break

            action = max(state_actions.items(), key=lambda x: x[1])[0]
            next_state = self._get_next_state(current_state, action)

            if next_state is None or not self.world.is_valid_position(
                    next_state.x, next_state.y, next_state.z):
                break

            path.append(next_state)
            current_state = next_state

        return path

    def analyze_training_results(self):
        logger.info("Generating training analysis...")

        self.analyzer.plot_training_progress()

        self.policy_analyzer.plot_policy_evolution()

        visit_stats = self.state_tracker.get_visit_statistics()
        logger.info("\nState Visitation Statistics:")
        for key, value in visit_stats.items():
            logger.info(f"{key}: {value}")

        final_policy = self.policy_analyzer.analyze_policy(self.q_table)
        logger.info("\nFinal Policy Analysis:")
        logger.info(
            f"Action distribution: {final_policy['action_distribution']}")
        logger.info(
            f"State coverage: {final_policy.get('state_coverage', 0):.2f}")

        return {
            'visit_statistics': visit_stats,
            'final_policy': final_policy,
            'training_history': self.analyzer.episode_rewards,
            'q_value_stats': {
                'mean': np.mean([max(actions.values())
                                 for actions in self.q_table.values()]),
                'max': np.max([max(actions.values())
                               for actions in self.q_table.values()]),
                'min': np.min([min(actions.values())
                               for actions in self.q_table.values()])
            }
        }
