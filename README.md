# 3D Drone Navigation System

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=flat&logo=python&logoColor=white)](https://matplotlib.org/)

A 3D urban drone-navigation simulation that benchmarks classical search, metaheuristic, and **reinforcement-learning** approaches for obstacle-aware pathfinding. Built as part of **Artificial Intelligence (CSAI 301)** at Zewail City.

## Algorithms

| Category | Algorithms |
|---|---|
| **Uninformed search** | BFS, DFS, Iterative Deepening Search, Uniform Cost Search |
| **Informed search** | A* (Euclidean & Manhattan), Greedy best-first |
| **Local / metaheuristic** | Hill Climbing, Simulated Annealing, Genetic Algorithm |
| **Reinforcement learning** | Q-Learning with reward shaping, epsilon-greedy exploration, Q-value checkpoints, policy/state analysis |

Each algorithm is evaluated for **success rate, path length, execution time, distance, altitude changes, and peak memory**, and the best paths are rendered as animated 3D visualizations.

## Repository Structure

```
3D-Drone-Navigation/
├── main.py                      # benchmark runner: builds world, runs all algorithms + Q-learning, visualizes
├── algorithms/
│   ├── uninformed/              # BFS, DFS, IDS, UCS
│   ├── informed/                # A*, Greedy
│   ├── local/                   # Hill Climbing, Simulated Annealing, Genetic
│   └── reinforcement/           # Q-learning agent, reward shaping, checkpointer, analyzers
├── environment/
│   ├── state.py                 # DroneState3D
│   ├── world.py                 # GridWorld3D with obstacles
│   └── exceptions.py
├── utils/
│   ├── factory.py               # predefined city navigation scenarios
│   ├── metrics.py               # PathMetrics / RLMetrics / AlgorithmMetrics
│   └── world_generator.py       # realistic obstacle generation
├── visualization/
│   └── visualizer.py            # animated 3D path renderers (Matplotlib mpl_toolkits)
├── config/settings.py           # navigation, world, RL, and visualization configs
├── docs/
│   └── 3D_Drone_Navigation_Report.docx
├── requirements.txt
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
python main.py
```

This generates a full benchmark table across all algorithms and Q-learning, then animates the best paths in 3D.

## Dependencies

numpy · matplotlib · pandas · scipy · tabulate · plotly · numba · seaborn

## Authors

- **Ahmed Mossad** — Data Science & AI, Zewail City
- **Safey Elrahman** — Data Science & AI, Zewail City
- **Mostafa Mohamed** — Data Science & AI, Zewail City
- **Baher Nader** — Data Science & AI, Zewail City