import json
import os
from typing import Dict, Tuple
from datetime import datetime
from environment.state import DroneState3D


class QCheckpointer:
    def __init__(self, checkpoint_dir: str = 'checkpoints'):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def _serialize_state(self, state: DroneState3D) -> str:
        return f"{state.x},{state.y},{state.z}"

    def _deserialize_state(self, state_str: str) -> DroneState3D:
        x, y, z = map(int, state_str.split(','))
        return DroneState3D(x, y, z, battery=100.0)

    def _serialize_action(self, action: Tuple[int, int, int]) -> str:
        return f"{action[0]},{action[1]},{action[2]}"

    def _deserialize_action(self, action_str: str) -> Tuple[int, int, int]:
        return tuple(map(int, action_str.split(',')))

    def save_checkpoint(self, q_table: Dict, episode: int, metrics: Dict = None):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        serializable_q_table = {}
        for state, actions in q_table.items():
            state_str = self._serialize_state(state)
            serializable_q_table[state_str] = {
                self._serialize_action(action): value
                for action, value in actions.items()
            }

        checkpoint = {
            'episode': episode,          
            'q_table': serializable_q_table,  
            'metrics': metrics,         
            'timestamp': timestamp   
        }

        filepath = os.path.join(
            self.checkpoint_dir,
            f'checkpoint_ep{episode}_{timestamp}.json'
        )

        with open(filepath, 'w') as f:
            json.dump(checkpoint, f)
        return filepath

    def load_checkpoint(self, checkpoint_path: str) -> Tuple[Dict, int, Dict]:
        with open(checkpoint_path, 'r') as f:
            checkpoint = json.load(f)

        q_table = {}
        for state_str, actions in checkpoint['q_table'].items():
            state = self._deserialize_state(state_str)
            q_table[state] = {
                self._deserialize_action(action_str): value
                for action_str, value in actions.items()
            }

        return q_table, checkpoint['episode'], checkpoint['metrics']
