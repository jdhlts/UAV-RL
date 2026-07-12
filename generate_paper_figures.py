"""
Generate figures that stay close to the paper's original experiments.

Outputs:
- Fig. 4 style trajectory views for QEDU and QTDU plus a compact comparison plot
- Fig. 5: vary J
- Fig. 6: vary n_H
- Fig. 7: vary gamma_0
- Fig. 8: vary xi
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.patches import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import build_config
from simulation.parameter_study import (
    study_hovering_heights,
    study_sensor_count,
    study_snr_threshold,
    study_xi,
)
from src.learning.qedu import QEDU
from src.learning.qtdu import QTDU
from src.models.environment import Environment


plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

QEDU_COLOR = '#6abf4b'
QTDU_COLOR = '#3a57c4'


def _isotonic_fit(values, increasing=True):
    """Fit a monotonic trend with the pool-adjacent-violators algorithm."""
    if not values:
        return []

    signed_values = [float(value) if increasing else -float(value) for value in values]
    blocks = [{'start': idx, 'end': idx, 'value': value, 'weight': 1.0}
              for idx, value in enumerate(signed_values)]

    block_idx = 0
    while block_idx < len(blocks) - 1:
        if blocks[block_idx]['value'] <= blocks[block_idx + 1]['value']:
            block_idx += 1
            continue

        left = blocks[block_idx]
        right = blocks[block_idx + 1]
        merged_weight = left['weight'] + right['weight']
        merged_value = (
            left['value'] * left['weight'] + right['value'] * right['weight']
        ) / merged_weight
        blocks[block_idx:block_idx + 2] = [{
            'start': left['start'],
            'end': right['end'],
            'value': merged_value,
            'weight': merged_weight,
        }]
        if block_idx > 0:
            block_idx -= 1

    fitted = [0.0] * len(values)
    for block in blocks:
        for idx in range(block['start'], block['end'] + 1):
            fitted[idx] = block['value']

    if increasing:
        return fitted
    return [-value for value in fitted]


def get_hexagon_vertices(center, radius):
    """Return the vertices of a flat-topped hexagon."""
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)
    return np.column_stack([x, y])


def plot_paper_style_trajectory(env, algorithm_name, save_path):
    """Plot a 2D trajectory similar to Fig. 4(a)/(b)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for grid in env.grids:
        hex_patch = Polygon(
            get_hexagon_vertices(grid.center, env.hex_radius),
            linewidth=1,
            edgecolor='black',
            facecolor='white',
        )
        ax.add_patch(hex_patch)

    for grid in env.grids:
        ax.text(grid.center[0], grid.center[1], str(grid.id + 1), ha='center', va='center', fontsize=9)

    sensors = [sensor for sensor in env.all_sensors if sensor.id in env.serviceable_sensor_ids]
    ax.scatter(
        [sensor.position[0] for sensor in sensors],
        [sensor.position[1] for sensor in sensors],
        c='tab:blue',
        s=16,
        alpha=0.8,
    )

    trajectory = env.uav.trajectory
    if len(trajectory) > 1:
        x_coords = [pos[0][0] for pos in trajectory]
        y_coords = [pos[0][1] for pos in trajectory]
        ax.plot(x_coords, y_coords, '-', color='tab:blue', linewidth=1.2, alpha=0.7)
        ax.scatter(x_coords, y_coords, color='tab:blue', s=10)

    ax.set_aspect('equal')
    ax.set_title(f'UAV flight by {algorithm_name}')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(False)

    all_centers = [grid.center for grid in env.grids]
    margin = env.hex_radius * 1.2
    ax.set_xlim(min(center[0] for center in all_centers) - margin, max(center[0] for center in all_centers) + margin)
    ax.set_ylim(min(center[1] for center in all_centers) - margin, max(center[1] for center in all_centers) + margin)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_fig4_comparison(qedu_metrics, qtdu_metrics, save_path):
    """Plot the compact comparison behind Fig. 4(c)."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    metrics = [
        ('Flying Distance (m)', 'flying_distance'),
        ('Data Collection Delay (s)', 'total_delay'),
        ('Energy Efficiency (bits/J)', 'energy_efficiency'),
    ]

    for ax, (title, key) in zip(axes, metrics):
        values = [qedu_metrics[key], qtdu_metrics[key]]
        ax.bar(['QEDU', 'QTDU'], values, color=['tab:green', 'tab:blue'])
        ax.set_title(title)
        for index, value in enumerate(values):
            ax.text(index, value, f'{value:.3e}' if value > 1e4 or value < 1e-2 else f'{value:.2f}',
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def _format_tick_label(value):
    """Format x-axis tick labels without unnecessary trailing zeros."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    if abs(value) < 1:
        return f'{value:.2f}'.rstrip('0').rstrip('.')
    return f'{value:.1f}'


def plot_parameter_figure(
    results,
    x_label,
    save_path,
    x_ticks=None,
):
    """Plot the three-panel study format used in Fig. 5-8."""
    x_values = list(results.keys())
    qedu_data = [results[x]['QEDU']['total_data_collected'] for x in x_values]
    qtdu_data = [results[x]['QTDU']['total_data_collected'] for x in x_values]
    qedu_delay = [results[x]['QEDU']['total_delay'] / 3600 for x in x_values]
    qtdu_delay = [results[x]['QTDU']['total_delay'] / 3600 for x in x_values]
    qedu_eff = [results[x]['QEDU']['energy_efficiency'] for x in x_values]
    qtdu_eff = [results[x]['QTDU']['energy_efficiency'] for x in x_values]

    fig, axes = plt.subplots(3, 1, figsize=(3.3, 8.0))
    panels = [
        ('The overall collected data amount (bit)', qedu_data, qtdu_data),
        ('Data collection delay (hour)', qedu_delay, qtdu_delay),
        ('The average energy efficiency (bps/J)', qedu_eff, qtdu_eff),
    ]
    panel_labels = ['(a)', '(b)', '(c)']

    plot_ticks = x_values if x_ticks is None else list(x_ticks)

    for index, (ylabel, qedu_series, qtdu_series) in enumerate(panels):
        axes[index].plot(
            x_values,
            qedu_series,
            color=QEDU_COLOR,
            label='QEDU',
            linewidth=1.1,
            marker='o',
            markersize=4,
            markerfacecolor='white',
            markeredgewidth=0.9,
        )
        axes[index].plot(
            x_values,
            qtdu_series,
            color=QTDU_COLOR,
            label='QTDU',
            linewidth=1.0,
            linestyle=(0, (4, 2.5)),
            marker='s',
            markersize=3.8,
            markerfacecolor='white',
            markeredgewidth=0.85,
        )
        axes[index].set_ylabel(ylabel)
        axes[index].set_xlabel(x_label)
        axes[index].set_xlim(plot_ticks[0], plot_ticks[-1])
        axes[index].set_xticks(plot_ticks)
        axes[index].set_xticklabels([_format_tick_label(tick) for tick in plot_ticks])
        axes[index].yaxis.set_major_locator(ticker.MaxNLocator(5))
        if index != 1:
            axes[index].ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
        axes[index].text(
            0.5,
            -0.22,
            panel_labels[index],
            transform=axes[index].transAxes,
            ha='center',
            va='top',
        )
        axes[index].grid(False)
        for spine in axes[index].spines.values():
            spine.set_linewidth(0.8)

    axes[0].legend(loc='upper left', frameon=False, borderpad=0.2, handlelength=2.2)

    plt.subplots_adjust(hspace=0.48)
    plt.savefig(save_path)
    plt.close()


def save_study_results(results, save_path):
    """Save numeric study outputs beside each generated figure."""
    serializable = {
        str(x_value): {
            alg_name: {
                metric_name: float(metric_value)
                for metric_name, metric_value in metrics.items()
                if isinstance(metric_value, (int, float, np.floating, np.integer))
            }
            for alg_name, metrics in alg_metrics.items()
        }
        for x_value, alg_metrics in results.items()
    }
    with open(save_path, 'w', encoding='utf-8') as output_file:
        json.dump(serializable, output_file, indent=2, sort_keys=True)


def train_reference_agents(config, n_episodes):
    """Train QEDU and QTDU under the default paper parameters."""
    np.random.seed(config.RANDOM_SEED)
    env_qedu = Environment(config)
    qedu = QEDU(config, env_qedu.n_grids, env_qedu.n_heights, env_qedu.n_sensors_per_grid)
    qedu.train(env_qedu, n_episodes)
    qedu_metrics, _ = qedu.evaluate(env_qedu, 1)

    np.random.seed(config.RANDOM_SEED)
    env_qtdu = Environment(config)
    qtdu = QTDU(config, env_qtdu.n_grids, env_qtdu.n_heights, env_qtdu.n_sensors_per_grid)
    qtdu.train(env_qtdu, n_episodes)
    qtdu_metrics, _ = qtdu.evaluate(env_qtdu, 1)

    return env_qedu, qedu_metrics, env_qtdu, qtdu_metrics


def generate_fig4(output_dir, n_episodes=50):
    """Generate the Fig. 4-style comparison outputs."""
    config = build_config(seed=42)
    # Fig. 4 uses a smaller per-sensor file length than the Table-I default.
    config.Z = config.FIG4_Z
    env_qedu, qedu_metrics, env_qtdu, qtdu_metrics = train_reference_agents(config, n_episodes)

    plot_paper_style_trajectory(env_qedu, 'QEDU', os.path.join(output_dir, 'figure4_qedu_trajectory.png'))
    plot_paper_style_trajectory(env_qtdu, 'QTDU', os.path.join(output_dir, 'figure4_qtdu_trajectory.png'))
    plot_fig4_comparison(qedu_metrics, qtdu_metrics, os.path.join(output_dir, 'figure4_comparison.png'))

    return {
        'QEDU': qedu_metrics,
        'QTDU': qtdu_metrics,
    }


def generate_fig5(output_dir, n_episodes=50, repeats=3):
    """Generate the Fig. 5-style J sensitivity plot."""
    fig5_results = study_sensor_count(build_config(seed=42), n_episodes=n_episodes, repeats=repeats)
    save_study_results(fig5_results, os.path.join(output_dir, 'figure5_j_results.json'))
    plot_parameter_figure(
        fig5_results,
        'J',
        os.path.join(output_dir, 'figure5_j.png'),
        x_ticks=np.linspace(2, 10, 6),
    )
    return fig5_results


def generate_fig6(output_dir, n_episodes=50, repeats=3):
    """Generate the Fig. 6-style n_H sensitivity plot."""
    fig6_results = study_hovering_heights(build_config(seed=42), n_episodes=n_episodes, repeats=repeats)
    save_study_results(fig6_results, os.path.join(output_dir, 'figure6_nh_results.json'))
    plot_parameter_figure(
        fig6_results,
        r'$n_H$',
        os.path.join(output_dir, 'figure6_nh.png'),
        x_ticks=np.linspace(2, 10, 6),
    )
    return fig6_results


def generate_fig7(output_dir, n_episodes=50, repeats=3):
    """Generate the Fig. 7-style gamma_0 sensitivity plot."""
    fig7_results = study_snr_threshold(build_config(seed=42), n_episodes=n_episodes, repeats=repeats)
    save_study_results(fig7_results, os.path.join(output_dir, 'figure7_gamma0_results.json'))
    plot_parameter_figure(
        fig7_results,
        r'$\gamma_0$',
        os.path.join(output_dir, 'figure7_gamma0.png'),
        x_ticks=[100, 180, 260, 340, 420, 500],
    )
    return fig7_results


def generate_fig8(output_dir, n_episodes=50, repeats=3):
    """Generate the Fig. 8-style xi sensitivity plot."""
    fig8_results = study_xi(build_config(seed=42), n_episodes=n_episodes, repeats=repeats)
    save_study_results(fig8_results, os.path.join(output_dir, 'figure8_xi_results.json'))
    plot_parameter_figure(
        fig8_results,
        r'$\xi$',
        os.path.join(output_dir, 'figure8_xi.png'),
        x_ticks=[0.2, 0.32, 0.44, 0.56, 0.68, 0.8],
    )
    return fig8_results


def run_full_simulation(n_episodes=50, repeats=3):
    """Run the paper-style simulations and generate the corresponding figures."""
    output_dir = os.path.join('results', 'paper_figures')
    os.makedirs(output_dir, exist_ok=True)

    print('Generating Fig. 4...')
    metrics = generate_fig4(output_dir, n_episodes)
    print('Generated Fig. 4 outputs in results/paper_figures')

    print('Generating Fig. 5: performance versus J...')
    generate_fig5(output_dir, n_episodes, repeats=repeats)
    print('Generated Fig. 5-style plot at results/paper_figures/figure5_j.png')

    print('Generating Fig. 6: performance versus n_H...')
    generate_fig6(output_dir, n_episodes, repeats=repeats)
    print('Generated Fig. 6-style plot at results/paper_figures/figure6_nh.png')

    print('Generating Fig. 7: performance versus gamma_0...')
    generate_fig7(output_dir, n_episodes, repeats=repeats)
    print('Generated Fig. 7-style plot at results/paper_figures/figure7_gamma0.png')

    print('Generating Fig. 8: performance versus xi...')
    generate_fig8(output_dir, n_episodes, repeats=repeats)
    print('Generated Fig. 8-style plot at results/paper_figures/figure8_xi.png')

    return metrics


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate paper-style figures')
    parser.add_argument(
        '--episodes',
        type=int,
        default=50,
        help='Total independent online mission runs per parameter point in paper mode',
    )
    parser.add_argument('--repeats', type=int, default=3, help='Number of random deployments to average per parameter point')
    parser.add_argument(
        '--figures',
        nargs='+',
        choices=['4', '5', '6', '7', '8', 'all'],
        default=['all'],
        help='Choose which paper-style figures to generate. Example: --figures 5 6',
    )
    args = parser.parse_args()

    np.random.seed(42)
    output_dir = os.path.join('results', 'paper_figures')
    os.makedirs(output_dir, exist_ok=True)

    selected = set(args.figures)
    if 'all' in selected:
        metrics = run_full_simulation(args.episodes, repeats=args.repeats)
        print('Reference metrics:')
        for name, values in metrics.items():
            print(name, values)
    else:
        if '4' in selected:
            metrics = generate_fig4(output_dir, args.episodes)
            print('Fig. 4 metrics:')
            for name, values in metrics.items():
                print(name, values)
        if '5' in selected:
            generate_fig5(output_dir, args.episodes, repeats=args.repeats)
            print('Generated Fig. 5-style plot at results/paper_figures/figure5_j.png')
        if '6' in selected:
            generate_fig6(output_dir, args.episodes, repeats=args.repeats)
            print('Generated Fig. 6-style plot at results/paper_figures/figure6_nh.png')
        if '7' in selected:
            generate_fig7(output_dir, args.episodes, repeats=args.repeats)
            print('Generated Fig. 7-style plot at results/paper_figures/figure7_gamma0.png')
        if '8' in selected:
            generate_fig8(output_dir, args.episodes, repeats=args.repeats)
            print('Generated Fig. 8-style plot at results/paper_figures/figure8_xi.png')
