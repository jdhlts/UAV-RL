"""
Run QTDU simulation.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from config import build_config
from src.models.environment import Environment
from src.learning.qtdu import QTDU
from visualization.plot_trajectory import plot_uav_trajectory
from visualization.plot_results import plot_training_history


def main():
    """Run QTDU simulation."""
    np.random.seed(42)

    config = build_config(seed=42)
    env = Environment(config)

    print(f"Environment: {env.n_grids} grids, {len(env.all_sensors)} sensors")

    # Create and train QTDU
    qtdu = QTDU(config, env.n_grids, env.n_heights, env.n_sensors_per_grid)

    print("Training QTDU...")
    history = qtdu.train(env, n_episodes=50)

    # Evaluate
    print("\nEvaluating...")
    results = qtdu.evaluate(env, n_episodes=1)
    metrics = results[0]

    print("\nQTDU Results:")
    print(f"  Data: {metrics['total_data_collected']:.0f} bits")
    print(f"  Energy: {metrics['total_energy_consumed']:.0f} J")
    print(f"  Efficiency: {metrics['energy_efficiency']:.2f} bits/J")
    print(f"  Delay: {metrics['total_delay']:.2f} s")

    # Visualize
    os.makedirs('../results/figures', exist_ok=True)
    plot_uav_trajectory(env, "QTDU", save_path='../results/figures/qtdu_trajectory.png')
    plot_training_history(history, "QTDU", save_path='../results/figures/qtdu_training.png')

    print("\nFigures saved to ../results/figures/")


if __name__ == '__main__':
    main()
