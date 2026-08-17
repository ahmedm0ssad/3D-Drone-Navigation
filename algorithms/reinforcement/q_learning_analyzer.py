import numpy as np
import matplotlib.pyplot as plt
from typing import Dict


class QLearningAnalyzer:
    def __init__(self):
        self.episode_rewards = []
        self.episode_lengths = []
        self.q_value_statistics = []
        self.exploration_rates = []

    def record_episode(self, total_reward: float, episode_length: int,
                       q_values: Dict, epsilon: float):
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(episode_length)

        all_q_values = [v for state_actions in q_values.values()
                        for v in state_actions.values()]
        q_stats = {
            'mean': np.mean(all_q_values),
            'max': np.max(all_q_values),
            'min': np.min(all_q_values)
        }
        self.q_value_statistics.append(q_stats)
        self.exploration_rates.append(epsilon)

    def plot_training_progress(self, window_size: int = 100):
        plt.figure(figsize=(15, 10))

        plt.subplot(2, 2, 1)
        smoothed_rewards = np.convolve(self.episode_rewards,
                                       np.ones(window_size)/window_size, 'valid')
        plt.plot(smoothed_rewards)
        plt.title('Smoothed Episode Rewards')
        plt.xlabel('Episode')
        plt.ylabel('Reward')

        plt.subplot(2, 2, 2)
        smoothed_lengths = np.convolve(self.episode_lengths,
                                       np.ones(window_size)/window_size, 'valid')
        plt.plot(smoothed_lengths)
        plt.title('Episode Lengths Over Time')
        plt.xlabel('Episode')
        plt.ylabel('Length')

        plt.subplot(2, 2, 3)
        means = [stats['mean'] for stats in self.q_value_statistics]
        maxs = [stats['max'] for stats in self.q_value_statistics]
        mins = [stats['min'] for stats in self.q_value_statistics]
        plt.plot(means, label='Mean Q-value')
        plt.plot(maxs, label='Max Q-value')
        plt.plot(mins, label='Min Q-value')
        plt.title('Q-value Statistics')
        plt.xlabel('Episode')
        plt.ylabel('Q-value')
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(self.exploration_rates)
        plt.title('Exploration Rate (Epsilon)')
        plt.xlabel('Episode')
        plt.ylabel('Epsilon')

        plt.tight_layout()
        plt.show()
