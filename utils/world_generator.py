import numpy as np
from typing import Set, Tuple
from config.settings import WorldConfig 


def create_realistic_obstacles(config: WorldConfig) -> Set[Tuple[int, int, int]]:
    """
    Generate realistic building-like obstacles in the world.
    """
    # np.random.seed(config.seed)
    obstacles = set()
    width, height, depth = config.dimensions

    # Calculate number of buildings based on density
    area = width * height
    num_buildings = int(area * config.obstacle_density)

    for _ in range(num_buildings):
        # Random building position
        building_width = np.random.randint(
            config.min_building_size[0],
            config.max_building_size[0] + 1
        )
        building_height = np.random.randint(
            config.min_building_size[1],
            config.max_building_size[1] + 1
        )

        # Random position ensuring building fits within world
        x = np.random.randint(0, width - building_width + 1)
        y = np.random.randint(0, height - building_height + 1)

        # Random building height
        z_height = np.random.randint(
            config.min_building_height,
            config.max_building_height + 1
        )

        # Add building blocks
        for dx in range(building_width):
            for dy in range(building_height):
                for dz in range(z_height):
                    obstacles.add((x + dx, y + dy, dz))

    return obstacles
