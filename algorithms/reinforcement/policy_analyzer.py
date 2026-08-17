import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple
import seaborn as sns
from environment.state import DroneState3D


class PolicyAnalyzer:
    def __init__(self):
        self.action_preferences = {}
        self.state_values = {}
        self.state_visits = {}
        self.policy_history = []

        # Add action interpretation mapping
        self.action_meanings = {
            (-1, -1, -1): "Diagonal Down-Back-Left",
            (-1, -1, 0): "Horizontal Back-Left",
            (-1, -1, 1): "Diagonal Up-Back-Left",
            (-1, 0, -1): "Diagonal Down-Back",
            (-1, 0, 0): "Back",
            (-1, 0, 1): "Diagonal Up-Back",
            (-1, 1, -1): "Diagonal Down-Back-Right",
            (-1, 1, 0): "Horizontal Back-Right",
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
            (1, -1, 0): "Horizontal Forward-Left",
            (1, -1, 1): "Diagonal Up-Forward-Left",
            (1, 0, -1): "Diagonal Down-Forward",
            (1, 0, 0): "Forward",
            (1, 0, 1): "Diagonal Up-Forward",
            (1, 1, -1): "Diagonal Down-Forward-Right",
            (1, 1, 0): "Horizontal Forward-Right",
            (1, 1, 1): "Diagonal Up-Forward-Right"
        }

    def analyze_policy(self, q_table: Dict) -> Dict:
        policy_stats = {
            'action_distribution': self._analyze_action_distribution(q_table),
            'state_coverage': len(q_table) / (self.world_size if hasattr(self, 'world_size') else 1),
            'value_stats': self._analyze_value_distribution(q_table)
        }
        self.policy_history.append(policy_stats)
        return policy_stats

    def _analyze_action_distribution(self, q_table: Dict) -> Dict:
        action_counts = {}
        action_interpretations = {}

        for state, actions in q_table.items():
            if actions:
                best_action = max(actions.items(), key=lambda x: x[1])[0]
                action_counts[best_action] = action_counts.get(best_action, 0) + 1

                # Add action interpretation
                meaning = self.action_meanings.get(best_action, "Unknown Action")
                action_interpretations[best_action] = {
                    'count': action_counts[best_action],
                    'meaning': meaning,
                    'percentage': 0  # Will be calculated below
                }

        # Calculate percentages
        total_actions = sum(action_counts.values())
        for action in action_interpretations:
            action_interpretations[action]['percentage'] = (
                action_counts[action] / total_actions * 100
            )

        return action_interpretations

    def _analyze_value_distribution(self, q_table: Dict) -> Dict:
        all_values = [v for actions in q_table.values()
                      for v in actions.values()]
        return {
            'mean': np.mean(all_values),
            'std': np.std(all_values),
            'min': np.min(all_values),
            'max': np.max(all_values)
        }

    def plot_policy_evolution(self):
        if not self.policy_history:
            return

        epochs = range(len(self.policy_history))

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 2, 1)
        coverage = [stats['state_coverage'] for stats in self.policy_history]
        plt.plot(epochs, coverage)
        plt.title('State Space Coverage Over Time')
        plt.xlabel('Training Epoch')
        plt.ylabel('Coverage %')
        plt.subplot(1, 2, 2)
        means = [stats['value_stats']['mean'] for stats in self.policy_history]
        stds = [stats['value_stats']['std'] for stats in self.policy_history]
        plt.plot(epochs, means, label='Mean Q-value')
        plt.fill_between(epochs,
                         [m - s for m, s in zip(means, stds)],
                         [m + s for m, s in zip(means, stds)],
                         alpha=0.3)
        plt.title('Q-value Distribution Over Time')
        plt.xlabel('Training Epoch')
        plt.ylabel('Q-value')
        plt.legend()

        plt.tight_layout()
        plt.show()

    def print_action_analysis(self, q_table: Dict):
        action_stats = self._analyze_action_distribution(q_table)
        print("\nAction Distribution Analysis:")
        print("============================")
        for action, stats in sorted(action_stats.items(),
                                  key=lambda x: x[1]['count'],
                                  reverse=True):
            print(f"\nAction {action}:")
            print(f"  Movement: {stats['meaning']}")
            print(f"  Count: {stats['count']}")
            print(f"  Percentage: {stats['percentage']:.2f}%")
