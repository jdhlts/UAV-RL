"""
Paper-oriented parameter studies for QEDU and QTDU.

This module follows the four sensitivity studies reported in the paper:
- number of sensors per grid J
- number of hovering heights n_H
- SNR threshold gamma_0
- tradeoff parameter xi
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy
import numpy as np

from config import build_config
from src.models.environment import Environment
from src.learning.qedu import QEDU
from src.learning.qtdu import QTDU


def _average_metrics(metrics_list):
    """Average a list of metric dictionaries."""
    if not metrics_list:
        return {}

    numeric_keys = set()
    for metrics in metrics_list:
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.floating, np.integer)):
                numeric_keys.add(key)

    averaged = {}
    for key in numeric_keys:
        averaged[key] = float(np.mean([metrics.get(key, 0.0) for metrics in metrics_list]))

    total_data = averaged.get('total_data_collected', 0.0)
    total_energy = averaged.get('total_energy_consumed', 0.0)
    averaged['energy_efficiency'] = total_data / total_energy if total_energy > 0 else 0.0
    return averaged


def _single_mission_pair(config, n_runs=1, seed_stride=1):
    """
    Average multiple single-mission online runs.

    This follows the paper algorithms more closely than an offline train/eval
    split: Q-table updates happen within one mission and the reported metrics are
    collected from that same mission.
    """
    qedu_metrics_all = []
    qtdu_metrics_all = []

    for run_idx in range(n_runs):
        run_config = copy.deepcopy(config)
        run_config.RANDOM_SEED = config.RANDOM_SEED + run_idx * seed_stride

        np.random.seed(run_config.RANDOM_SEED)
        env_qedu = Environment(run_config)
        qedu = QEDU(run_config, env_qedu.n_grids, env_qedu.n_heights, env_qedu.n_sensors_per_grid)
        qedu_metrics_all.append(qedu.run_episode(env_qedu))

        np.random.seed(run_config.RANDOM_SEED)
        env_qtdu = Environment(run_config)
        qtdu = QTDU(run_config, env_qtdu.n_grids, env_qtdu.n_heights, env_qtdu.n_sensors_per_grid)
        qtdu_metrics_all.append(qtdu.run_episode(env_qtdu))

    return {
        'QEDU': _average_metrics(qedu_metrics_all),
        'QTDU': _average_metrics(qtdu_metrics_all),
    }


def _evaluate_pair(
    config,
    n_episodes,
    repeats=1,
    seed_stride=1000,
    greedy_eval=True,
    eval_episodes=1,
):
    """Train and evaluate QEDU and QTDU under the same config."""
    if getattr(config, 'PAPER_ONLINE_MISSION_MODE', False):
        qedu_metrics_all = []
        qtdu_metrics_all = []
        repeat_count = max(1, int(repeats))
        total_runs = max(1, int(n_episodes))
        base_runs = total_runs // repeat_count
        extra_runs = total_runs % repeat_count

        for repeat_idx in range(repeat_count):
            repeat_runs = base_runs + (1 if repeat_idx < extra_runs else 0)
            if repeat_runs <= 0:
                continue

            repeat_config = copy.deepcopy(config)
            repeat_config.RANDOM_SEED = config.RANDOM_SEED + repeat_idx * seed_stride
            repeated_metrics = _single_mission_pair(
                repeat_config,
                n_runs=repeat_runs,
                seed_stride=1,
            )
            qedu_metrics_all.append(repeated_metrics['QEDU'])
            qtdu_metrics_all.append(repeated_metrics['QTDU'])

        return {
            'QEDU': _average_metrics(qedu_metrics_all),
            'QTDU': _average_metrics(qtdu_metrics_all),
        }

    qedu_metrics_all = []
    qtdu_metrics_all = []

    for repeat_idx in range(repeats):
        repeat_config = copy.deepcopy(config)
        repeat_config.RANDOM_SEED = config.RANDOM_SEED + repeat_idx * seed_stride

        np.random.seed(repeat_config.RANDOM_SEED)
        env_qedu = Environment(repeat_config)
        qedu = QEDU(repeat_config, env_qedu.n_grids, env_qedu.n_heights, env_qedu.n_sensors_per_grid)
        qedu.train(env_qedu, n_episodes)
        qedu_metrics, _ = qedu.evaluate(env_qedu, eval_episodes, greedy=greedy_eval)
        qedu_metrics_all.append(qedu_metrics)

        np.random.seed(repeat_config.RANDOM_SEED)
        env_qtdu = Environment(repeat_config)
        qtdu = QTDU(repeat_config, env_qtdu.n_grids, env_qtdu.n_heights, env_qtdu.n_sensors_per_grid)
        qtdu.train(env_qtdu, n_episodes)
        qtdu_metrics, _ = qtdu.evaluate(env_qtdu, eval_episodes, greedy=greedy_eval)
        qtdu_metrics_all.append(qtdu_metrics)

    return {
        'QEDU': _average_metrics(qedu_metrics_all),
        'QTDU': _average_metrics(qtdu_metrics_all),
    }


def _online_window_pair(
    config,
    n_episodes,
    repeats=1,
    tail_episodes=10,
    seed_stride=1000,
):
    """
    Measure online learning performance over the last training window.

    This is useful for the xi study, where the paper discusses how the
    exploration/exploitation tradeoff affects the speed of Q-table expansion
    under a fixed training budget.
    """
    qedu_metrics_all = []
    qtdu_metrics_all = []

    for repeat_idx in range(repeats):
        repeat_config = copy.deepcopy(config)
        repeat_config.RANDOM_SEED = config.RANDOM_SEED + repeat_idx * seed_stride

        np.random.seed(repeat_config.RANDOM_SEED)
        env_qedu = Environment(repeat_config)
        qedu = QEDU(repeat_config, env_qedu.n_grids, env_qedu.n_heights, env_qedu.n_sensors_per_grid)
        qedu_history = [qedu.run_episode(env_qedu) for _ in range(n_episodes)]
        qedu_metrics_all.append(_average_metrics(qedu_history[-tail_episodes:]))

        np.random.seed(repeat_config.RANDOM_SEED)
        env_qtdu = Environment(repeat_config)
        qtdu = QTDU(repeat_config, env_qtdu.n_grids, env_qtdu.n_heights, env_qtdu.n_sensors_per_grid)
        qtdu_history = [qtdu.run_episode(env_qtdu) for _ in range(n_episodes)]
        qtdu_metrics_all.append(_average_metrics(qtdu_history[-tail_episodes:]))

    return {
        'QEDU': _average_metrics(qedu_metrics_all),
        'QTDU': _average_metrics(qtdu_metrics_all),
    }


def study_sensor_count(config, sensor_counts=(2, 4, 6, 8, 10), n_episodes=30, repeats=1):
    """Study the effect of the number of sensors per grid J."""
    results = {}
    for sensor_count in sensor_counts:
        config_j = copy.deepcopy(config)
        config_j.NUM_SENSORS_PER_GRID = sensor_count
        results[sensor_count] = _evaluate_pair(config_j, n_episodes, repeats=repeats)
    return results


def study_hovering_heights(config, height_counts=(2, 4, 6, 8, 10), n_episodes=30, repeats=1):
    """Study the effect of the number of hovering heights n_H."""
    results = {}
    for n_heights in height_counts:
        config_h = copy.deepcopy(config)
        config_h.N_H = n_heights
        config_h.HOVERING_HEIGHTS = [(idx + 1) * 10 for idx in range(n_heights)]
        # Keep the same deterministic deployment layout used by the J study.
        # Forcing candidate_count down to J changes the physical sensor
        # positions when only n_H should be varied, and artificially lowers
        # the serviceable-sensor count in Fig. 6.
        config_h.MAX_SENSOR_CANDIDATES = max(
            config_h.MAX_SENSOR_CANDIDATES,
            config_h.NUM_SENSORS_PER_GRID,
        )
        # The n_H study compares how adding recorded hovering candidates
        # changes the decision space. Reusing the cruise-recorded link quality
        # keeps that comparison focused on height diversity rather than extra
        # per-service fading samples.
        config_h.USE_FIXED_SERVICE_THROUGHPUT = True
        results[n_heights] = _evaluate_pair(config_h, n_episodes, repeats=repeats)
    return results


def study_snr_threshold(config, gamma_values=(100, 180, 260, 340, 420, 500), n_episodes=30, repeats=1):
    """Study the effect of the SNR threshold gamma_0 in linear scale."""
    results = {}
    for gamma_linear in gamma_values:
        config_g = copy.deepcopy(config)
        config_g.GAMMA_0_LINEAR = gamma_linear
        config_g.GAMMA_0_DB = 10 * np.log10(gamma_linear)
        config_g.MAX_SENSOR_CANDIDATES = max(
            config_g.MAX_SENSOR_CANDIDATES,
            config_g.NUM_SENSORS_PER_GRID,
        )
        # For the gamma_0 study, the paper is directly comparing the recorded
        # serviceability of links under different thresholds. Reusing the
        # cruise-recorded link realization keeps the service phase consistent
        # with Eq. (1) instead of injecting an extra time-varying channel.
        config_g.USE_FIXED_SERVICE_THROUGHPUT = True
        results[gamma_linear] = _evaluate_pair(config_g, n_episodes, repeats=repeats, greedy_eval=False, eval_episodes=5)
    return results


def study_xi(config, xi_values=(0.2, 0.32, 0.44, 0.56, 0.68, 0.8), n_episodes=30, repeats=1):
    """Study the effect of the tradeoff parameter xi."""
    results = {}
    for xi in xi_values:
        config_xi = copy.deepcopy(config)
        config_xi.XI = xi
        config_xi.MAX_SENSOR_CANDIDATES = max(
            config_xi.MAX_SENSOR_CANDIDATES,
            config_xi.NUM_SENSORS_PER_GRID,
        )
        # The xi study focuses on how the Q-table tradeoff behaves under a
        # fixed observed environment. Keeping the service throughput aligned
        # with the cruise-recorded links avoids washing out this effect with an
        # additional per-step channel resampling process not described in the
        # paper.
        config_xi.USE_FIXED_SERVICE_THROUGHPUT = True
        if getattr(config_xi, 'PAPER_ONLINE_MISSION_MODE', False):
            results[xi] = _evaluate_pair(config_xi, n_episodes, repeats=repeats)
        else:
            results[xi] = _online_window_pair(
                config_xi,
                n_episodes,
                repeats=repeats,
                tail_episodes=min(10, n_episodes),
            )
    return results


def main():
    """Run all paper-style parameter studies."""
    np.random.seed(42)
    config = build_config(seed=42)

    studies = {
        'J': study_sensor_count(config),
        'n_H': study_hovering_heights(config),
        'gamma_0': study_snr_threshold(config),
        'xi': study_xi(config),
    }

    for name, results in studies.items():
        print(f'\n{name} study')
        for value, metrics in results.items():
            qedu_eff = metrics['QEDU']['energy_efficiency']
            qtdu_eff = metrics['QTDU']['energy_efficiency']
            print(f'  {value}: QEDU={qedu_eff:.4e}, QTDU={qtdu_eff:.4e}')


if __name__ == '__main__':
    main()
