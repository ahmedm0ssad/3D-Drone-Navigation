from config.settings import NavigationConfig, WorldConfig, RLConfig
from algorithms.local.hill_climbing import HillClimbing3D
from algorithms.local.simulated_annealing import SimulatedAnnealing3D
from algorithms.local.genetic import GeneticAlgorithm3D
from algorithms.informed.A_star import AStarAlgorithm
from algorithms.informed.greedy import GreedyAlgorithm
from algorithms.uninformed.Breadth_first import BreadthFirstSearch3D
from algorithms.uninformed.Unifrom_Cost_search import UCSAlgorithm
from algorithms.uninformed.IDS import IterativeDeepeningSearch3D
from algorithms.uninformed.DFS import DepthFirstSearch3D
from algorithms.reinforcement.q_learning import QLearning
from utils.factory import ScenarioFactory
from utils.metrics import PathMetrics, RLMetrics, AlgorithmMetrics
from utils.world_generator import create_realistic_obstacles
from visualization.visualizer import AnimatedPathVisualizer3D
from visualization.simple import SimpleAnimatedPathVisualizer3D
from environment.state import DroneState3D
from environment.world import GridWorld3D
import matplotlib.pyplot as plt
import logging
from tabulate import tabulate
import statistics
import time
import copy
import tracemalloc


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('drone_navigation.log'),
            logging.StreamHandler()
        ]
    )


def evaluate_algorithm(algorithm, start: DroneState3D, goal: DroneState3D, num_runs: int = 1) -> AlgorithmMetrics:
    successful_runs = 0
    path_lengths, execution_times, distances, altitude_changes, memory_usages = [], [], [], [], []

    for _ in range(num_runs):
        tracemalloc.start()
        start_time = time.time()
        path = algorithm.find_path(start, goal)
        execution_time = time.time() - start_time
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        metrics = PathMetrics.calculate_metrics(path, goal)
        if metrics['success']:
            successful_runs += 1
            path_lengths.append(metrics['length'])
            distances.append(metrics['total_distance'])
            altitude_changes.append(metrics['altitude_changes'])
            execution_times.append(execution_time)
            memory_usages.append(peak / 10**6)

    return AlgorithmMetrics(
        success_rate=(successful_runs / num_runs) * 100,
        avg_path_length=statistics.mean(path_lengths) if path_lengths else 0,
        avg_execution_time=statistics.mean(
            execution_times) if execution_times else 0,
        avg_distance=statistics.mean(distances) if distances else 0,
        avg_altitude_changes=statistics.mean(
            altitude_changes) if altitude_changes else 0,
        avg_memory_usage=statistics.mean(memory_usages) if memory_usages else 0
    )


def evaluate_rl_agent(agent: QLearning,
                      start: DroneState3D,
                      goal: DroneState3D,
                      world: GridWorld3D,
                      num_episodes: int = 1000) -> RLMetrics:
    tracemalloc.start()
    start_time = time.time()

    episode_rewards = agent.train(start, goal, episodes=num_episodes)
    training_time = time.time() - start_time

    path = agent.get_best_path(start, goal)
    metrics = PathMetrics.calculate_metrics(path, goal)

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return RLMetrics(
        success_rate=100 if metrics['success'] else 0,
        avg_reward=sum(episode_rewards) / len(episode_rewards),
        avg_path_length=metrics['length'] if metrics['success'] else 0,
        avg_execution_time=training_time / num_episodes,
        training_time=training_time,
        avg_memory_usage=peak / 10**6,
        final_epsilon=agent.epsilon
    )


def visualize_rl_results(agent: QLearning,
                         start: DroneState3D,
                         goal: DroneState3D,
                         world: GridWorld3D,
                         episode_rewards: list):
    path = agent.get_best_path(start, goal)
    metrics = PathMetrics.calculate_metrics(path, goal)
    analyze = agent.analyze_training_results()

    if metrics['success']:
        visualizer = SimpleAnimatedPathVisualizer3D(world)
        visualizer.animate_path(
            path=path,
            start=start,
            goal=goal,
            title="Q-Learning Path Visualization"
        )


        plt.figure(figsize=(15, 5))
        plt.subplot(1, 2, 1)
        plt.plot(episode_rewards)
        plt.title('Episode Rewards Over Time')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')

        plt.subplot(1, 2, 2)
        plt.plot(agent.analyzer.episode_lengths)
        plt.title('Episode Lengths Over Time')
        plt.xlabel('Episode')
        plt.ylabel('Steps')
        plt.tight_layout()
        plt.show()


def main():
    world_config = WorldConfig()
    nav_config = NavigationConfig()
    rl_config = RLConfig()

    world = GridWorld3D(
        dimensions=world_config.dimensions,
        obstacles=create_realistic_obstacles(world_config)
    )
    scenarios = ScenarioFactory.create_city_navigation(world)

    nav_config_euclidean = copy.deepcopy(nav_config)
    nav_config_euclidean.heuristic_method = 'euclidean'
    nav_config_manhattan = copy.deepcopy(nav_config)
    nav_config_manhattan.heuristic_method = 'manhattan'

    algorithms = {
        'Hill Climbing': HillClimbing3D(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config),
        'Simulated Annealing': SimulatedAnnealing3D(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config),
        'Genetic': GeneticAlgorithm3D(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config),
        'A* (Euclidean)': AStarAlgorithm(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config_euclidean),
        'A* (Manhattan)': AStarAlgorithm(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config_manhattan),
        'Greedy (Euclidean)': GreedyAlgorithm(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config_euclidean),
        'Greedy (Manhattan)': GreedyAlgorithm(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config_manhattan),
        'UCS': UCSAlgorithm(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config),
        'BFS': BreadthFirstSearch3D(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config),
        'DFS': DepthFirstSearch3D(world=world, eval_func=lambda s, g: s.distance_to(g), config=nav_config)
    }

    for scenario in scenarios:
        print(f"\nRunning scenario: {scenario['name']}")
        print(f"Description: {scenario['description']}")

        results = []
        for algo_name, algorithm in algorithms.items():
            metrics = evaluate_algorithm(
                algorithm, scenario['start'], scenario['goal'], num_runs=nav_config.num_runs)
            results.append([
                algo_name,
                f"{metrics.success_rate:.1f}%",
                f"{metrics.avg_path_length:.1f}",
                f"{metrics.avg_execution_time:.3f}s",
                f"{metrics.avg_distance:.1f}",
                f"{metrics.avg_altitude_changes:.1f}",
                f"{metrics.avg_memory_usage:.3f} MB"
            ])

        headers = ["Algorithm", "Success Rate", "Avg Path Length",
                   "Avg Time", "Avg Distance", "Avg Alt Changes", "Avg Memory Usage"]
        print("\n" + tabulate(results, headers=headers, tablefmt="grid"))

        for algo_name, algorithm in algorithms.items():
            print(f"\nVisualizing algorithm: {algo_name}")
            path = algorithm.find_path(scenario['start'], scenario['goal'])
            metrics = PathMetrics.calculate_metrics(path, scenario['goal'])
            metrics = PathMetrics.calculate_metrics(path, scenario['goal'])

            if metrics['success']:
                visualizer = SimpleAnimatedPathVisualizer3D(world)
                visualizer.animate_path(
                    path=path,
                    start=scenario['start'],
                    goal=scenario['goal'],
                    title=f"{scenario['name']} - {algo_name}"
                )
            else:
                print(
                    f"No successful path found by {algo_name} for visualization.")

        print("\nEvaluating Q-learning Agent")
        q_agent = QLearning(
            world=world,
            learning_rate=rl_config.learning_rate,
            discount_factor=rl_config.discount_factor,
            epsilon=rl_config.initial_epsilon,
            checkpoint_interval=rl_config.checkpoint_interval,
            goal_reward=rl_config.goal_reward,
            step_penalty=rl_config.step_penalty,
            collision_penalty=rl_config.collision_penalty,
            altitude_penalty_factor=rl_config.altitude_penalty_factor,
            distance_reward_factor=rl_config.distance_reward_factor,
            battery_penalty_factor=rl_config.battery_penalty_factor
        )

        rl_metrics = evaluate_rl_agent(
            q_agent,
            scenario['start'],
            scenario['goal'],
            world,
            num_episodes=rl_config.episodes
        )

        rl_results = [
            ["Q-Learning",
             f"{rl_metrics.success_rate:.1f}%",
             f"{rl_metrics.avg_path_length:.1f}",
             f"{rl_metrics.training_time:.3f}s",
             f"{rl_metrics.avg_reward:.2f}",
             f"{rl_metrics.avg_memory_usage:.3f} MB",
             f"{rl_metrics.final_epsilon:.3f}"]]

        rl_headers = ["Algorithm", "Success Rate", "Path Length",
                      "Training Time", "Avg Reward", "Memory Usage", "Final Epsilon"]
        print("\nQ-Learning Results:")
        print(tabulate(rl_results, headers=rl_headers, tablefmt="grid"))

        if rl_metrics.success_rate > 0:
            visualize_rl_results(
                q_agent,
                scenario['start'],
                scenario['goal'],
                world,
                q_agent.analyzer.episode_rewards
            )


if __name__ == "__main__":
    setup_logging()
    main()
