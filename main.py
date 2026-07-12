"""
Main entry point for UAV Data Collection Simulation.
"""

import os
import sys
import argparse
import numpy as np

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import build_config
from src.models.environment import Environment
from src.learning.qedu import QEDU
from src.learning.qtdu import QTDU
from visualization.plot_trajectory import plot_uav_trajectory
from visualization.plot_results import (
    plot_training_history, plot_comparison,
)


def run_qedu_simulation(config, n_episodes=100, output_dir='results'):
    """
    Run QEDU simulation.

    Args:
        config: Configuration object
        n_episodes: Number of training episodes
        output_dir: Output directory for results

    Returns:
        Trained QEDU agent and environment
    """
    print("=" * 60)
    print("Running QEDU (Energy Efficiency Optimization)")
    print("=" * 60)

    # Create environment
    env = Environment(config)
    print(f"Environment created: {env.n_grids} grids, {len(env.all_sensors)} sensors")

    # Create QEDU agent
    qedu = QEDU(config, env.n_grids, env.n_heights, env.n_sensors_per_grid)

    # Train
    print(f"\nTraining for {n_episodes} episodes...")
    history = qedu.train(env, n_episodes)

    # Evaluate
    print("\nEvaluating trained policy...")
    eval_results = qedu.evaluate(env, n_episodes=1)
    metrics = eval_results[0]

    print("\nQEDU Performance Metrics:")
    print(f"  Total Data Collected: {metrics['total_data_collected']:.0f} bits")
    print(f"  Total Energy Consumed: {metrics['total_energy_consumed']:.6e} J")
    print(f"  Energy Efficiency: {metrics['energy_efficiency']:.6e} bits/J")
    print(f"  Total Delay: {metrics['total_delay']:.2f} s")
    print(f"  Flying Distance: {metrics['flying_distance']:.2f} m")
    print(f"  Hovering Time: {metrics['hovering_time']:.2f} s")
    print(f"  Steps: {metrics['steps']}")

    # Visualize
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f'{output_dir}/figures', exist_ok=True)

    plot_uav_trajectory(env, "QEDU", save_path=f'{output_dir}/figures/qedu_trajectory.png')
    plot_training_history(history, "QEDU", save_path=f'{output_dir}/figures/qedu_training.png')

    print(f"\nFigures saved to {output_dir}/figures/")

    return qedu, env, metrics


def run_qtdu_simulation(config, n_episodes=100, output_dir='results'):
    """
    Run QTDU simulation.

    Args:
        config: Configuration object
        n_episodes: Number of training episodes
        output_dir: Output directory for results

    Returns:
        Trained QTDU agent and environment
    """
    print("\n" + "=" * 60)
    print("Running QTDU (Throughput Optimization)")
    print("=" * 60)

    # Create environment
    env = Environment(config)
    print(f"Environment created: {env.n_grids} grids, {len(env.all_sensors)} sensors")

    # Create QTDU agent
    qtdu = QTDU(config, env.n_grids, env.n_heights, env.n_sensors_per_grid)

    # Train
    print(f"\nTraining for {n_episodes} episodes...")
    history = qtdu.train(env, n_episodes)

    # Evaluate
    print("\nEvaluating trained policy...")
    metrics, all_eval = qtdu.evaluate(env, n_episodes=5)

    print("\nQTDU Performance Metrics:")
    print(f"  Total Data Collected: {metrics['total_data_collected']:.0f} bits")
    print(f"  Total Energy Consumed: {metrics['total_energy_consumed']:.6e} J")
    print(f"  Energy Efficiency: {metrics['energy_efficiency']:.6e} bits/J")
    print(f"  Total Delay: {metrics['total_delay']:.2f} s")
    print(f"  Flying Distance: {metrics['flying_distance']:.2f} m")
    print(f"  Hovering Time: {metrics['hovering_time']:.2f} s")
    print(f"  Steps: {metrics['steps']}")

    # Visualize
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f'{output_dir}/figures', exist_ok=True)

    plot_uav_trajectory(env, "QTDU", save_path=f'{output_dir}/figures/qtdu_trajectory.png')
    plot_training_history(history, "QTDU", save_path=f'{output_dir}/figures/qtdu_training.png')

    print(f"\nFigures saved to {output_dir}/figures/")

    return qtdu, env, metrics


def run_comparison(config, n_episodes=100, output_dir='results', seed=42):
    """
    Run both QEDU and QTDU and compare results.

    Args:
        config: Configuration object
        n_episodes: Number of training episodes
        output_dir: Output directory for results
        seed: Base random seed
    """
    print("=" * 60)
    print("Running QEDU vs QTDU Comparison")
    print("=" * 60)

    # Run QEDU under the reference random setting
    np.random.seed(seed)
    qedu_agent, qedu_env, qedu_metrics = run_qedu_simulation(config, n_episodes, output_dir)

    # Run QTDU under the same random setting for a fair paper-style comparison
    np.random.seed(seed)
    qtdu_agent, qtdu_env, qtdu_metrics = run_qtdu_simulation(config, n_episodes, output_dir)

    # Compare
    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    print(f"{'Metric':<25} {'QEDU':<15} {'QTDU':<15} {'Diff':<15}")
    print("-" * 70)

    for key in ['total_data_collected', 'total_energy_consumed', 'energy_efficiency',
                'total_delay', 'flying_distance', 'hovering_time', 'steps']:
        qedu_val = qedu_metrics[key]
        qtdu_val = qtdu_metrics[key]
        diff = ((qedu_val - qtdu_val) / qtdu_val * 100) if qtdu_val != 0 else 0
        if key in ('total_energy_consumed', 'energy_efficiency'):
            print(f"{key:<25} {qedu_val:<15.6e} {qtdu_val:<15.6e} {diff:+.1f}%")
        else:
            print(f"{key:<25} {qedu_val:<15.2f} {qtdu_val:<15.2f} {diff:+.1f}%")

    # Plot comparison
    plot_comparison(qedu_metrics, qtdu_metrics,
                   save_path=f'{output_dir}/figures/comparison.png')

    print(f"\nComparison figure saved to {output_dir}/figures/comparison.png")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='UAV Data Collection Simulation')
    parser.add_argument('--algorithm', type=str, default='both',
                       choices=['qedu', 'qtdu', 'both'],
                       help='Algorithm to run (default: both)')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of training episodes (default: 100)')
    parser.add_argument('--output', type=str, default='results',
                       help='Output directory (default: results)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')

    args = parser.parse_args()

    # Set random seed
    np.random.seed(args.seed)

    # Create configuration
    config = build_config(seed=args.seed)

    # Run simulation
    if args.algorithm == 'qedu':
        run_qedu_simulation(config, args.episodes, args.output)
    elif args.algorithm == 'qtdu':
        run_qtdu_simulation(config, args.episodes, args.output)
    else:
        run_comparison(config, args.episodes, args.output, args.seed)

    print("\n" + "=" * 60)
    print("Simulation completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
