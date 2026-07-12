"""
Performance results visualization.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_training_history(history, algorithm_name="QEDU", save_path=None):
    """
    Plot training history metrics.
    
    Args:
        history: Training history dictionary
        algorithm_name: Name of the algorithm
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot rewards
    axes[0, 0].plot(history['rewards'])
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title(f'{algorithm_name} - Training Rewards')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot data collected
    axes[0, 1].plot(history['data_collected'])
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Data Collected (bits)')
    axes[0, 1].set_title(f'{algorithm_name} - Data Collected')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot energy consumed
    axes[1, 0].plot(history['energy_consumed'])
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Energy Consumed (J)')
    axes[1, 0].set_title(f'{algorithm_name} - Energy Consumption')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot steps
    axes[1, 1].plot(history['steps'])
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Number of Steps')
    axes[1, 1].set_title(f'{algorithm_name} - Episode Length')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, axes


def plot_comparison(qedu_metrics, qtdu_metrics, save_path=None):
    """
    Plot comparison between QEDU and QTDU.
    
    Args:
        qedu_metrics: QEDU evaluation metrics
        qtdu_metrics: QTDU evaluation metrics
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # Extract metrics
    metrics_names = ['Data Collected', 'Energy Consumed', 'Energy Efficiency', 
                     'Total Delay', 'Flying Distance', 'Hovering Time']
    
    qedu_values = [
        qedu_metrics['total_data_collected'],
        qedu_metrics['total_energy_consumed'],
        qedu_metrics['energy_efficiency'],
        qedu_metrics['total_delay'],
        qedu_metrics['flying_distance'],
        qedu_metrics['hovering_time']
    ]
    
    qtdu_values = [
        qtdu_metrics['total_data_collected'],
        qtdu_metrics['total_energy_consumed'],
        qtdu_metrics['energy_efficiency'],
        qtdu_metrics['total_delay'],
        qtdu_metrics['flying_distance'],
        qtdu_metrics['hovering_time']
    ]
    
    # Plot each metric
    for idx, (name, qedu_val, qtdu_val) in enumerate(zip(metrics_names, qedu_values, qtdu_values)):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        x = ['QEDU', 'QTDU']
        y = [qedu_val, qtdu_val]
        colors = ['skyblue', 'lightcoral']
        
        bars = ax.bar(x, y, color=colors, edgecolor='black')
        ax.set_ylabel(name)
        ax.set_title(f'{name} Comparison')
        
        # Add value labels on bars
        for bar, val in zip(bars, y):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2f}' if isinstance(val, float) else f'{val:.0f}',
                   ha='center', va='bottom')
    
    plt.suptitle('QEDU vs QTDU Performance Comparison', fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, axes


def plot_parameter_study(results, parameter_name, metric_name, save_path=None):
    """
    Plot parameter sensitivity study results.
    
    Args:
        results: Dictionary with parameter values as keys and metrics as values
        parameter_name: Name of the studied parameter
        metric_name: Name of the metric to plot
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Extract data
    param_values = sorted(results.keys())
    
    if 'QEDU' in results[param_values[0]]:
        # Has both QEDU and QTDU results
        qedu_values = [results[p]['QEDU'][metric_name] for p in param_values]
        qtdu_values = [results[p]['QTDU'][metric_name] for p in param_values]
        
        ax.plot(param_values, qedu_values, 'o-', label='QEDU', linewidth=2)
        ax.plot(param_values, qtdu_values, 's-', label='QTDU', linewidth=2)
        ax.legend()
    else:
        # Single algorithm results
        metric_values = [results[p][metric_name] for p in param_values]
        ax.plot(param_values, metric_values, 'o-', linewidth=2)
    
    ax.set_xlabel(parameter_name)
    ax.set_ylabel(metric_name)
    ax.set_title(f'{metric_name} vs {parameter_name}')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax


def plot_energy_efficiency_comparison(qedu_metrics_list, qtdu_metrics_list, 
                                     labels, save_path=None):
    """
    Plot energy efficiency comparison across different scenarios.
    
    Args:
        qedu_metrics_list: List of QEDU metrics dictionaries
        qtdu_metrics_list: List of QTDU metrics dictionaries
        labels: Labels for each scenario
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    width = 0.35
    
    qedu_efficiency = [m['energy_efficiency'] for m in qedu_metrics_list]
    qtdu_efficiency = [m['energy_efficiency'] for m in qtdu_metrics_list]
    
    bars1 = ax.bar(x - width/2, qedu_efficiency, width, label='QEDU', color='skyblue')
    bars2 = ax.bar(x + width/2, qtdu_efficiency, width, label='QTDU', color='lightcoral')
    
    ax.set_xlabel('Scenario')
    ax.set_ylabel('Energy Efficiency (bits/Joule)')
    ax.set_title('Energy Efficiency Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax
