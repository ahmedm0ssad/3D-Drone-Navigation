from environment.state import DroneState3D
from environment.world import GridWorld3D
from typing import List, Dict


class ScenarioFactory:
    @staticmethod
    def create_city_navigation(world: GridWorld3D) -> List[Dict]:
        """
        Creates a list of predefined navigation scenarios for the 3D city environment.

        Args:
            world: The 3D grid world instance.

        Returns:
            A list of dictionaries, each representing a navigation scenario.
        """
        # np.random.seed(WorldConfig.seed)
        return [
            {
                'name': 'Cross-city navigation',
                'start': DroneState3D(2, 8, 10),
                'goal': DroneState3D(world.width-1, world.height-1, 5),
                'description': 'Navigate from one corner of the city to another'
            },
            {
                'name': 'Building avoidance',
                'start': DroneState3D(4, 4, 2),
                'goal': DroneState3D(world.width-4, world.height-4, 7),
                'description': 'Navigate through dense building area'
            },
            {
                'name': 'High-altitude navigation',
                'start': DroneState3D(0, world.height-1, 9),
                'goal': DroneState3D(world.width-1, 0, 9),
                'description': 'High-altitude diagonal crossing'
            }
        ]
