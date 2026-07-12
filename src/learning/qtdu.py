"""
QTDU: Q-learning based Throughput-maximizing Data collection for UAV.
Optimizes total throughput/data collection.

Paper reference:
- Reward: G_tilde_{mx,k_x_tilde}^{i,j} = T_{ijk_x_tilde}
- Algorithm 2
"""

import numpy as np
from .q_learning import QLearning


class QTDU(QLearning):
    """
    QTDU Algorithm: Throughput/Data Collection Optimization.

    Reward function: G = throughput (maximize throughput)
    """

    def __init__(self, config, n_grids, n_heights, n_sensors_per_grid):
        super().__init__(config, n_grids, n_heights, n_sensors_per_grid)
        self.service_time = config.TAU_0
        self.flying_power = config.P_V
        self.hovering_power = config.P_S
        self.uav_velocity = config.V

    def calculate_reward(self, throughput, flying_energy, hovering_energy):
        """
        Calculate reward based on throughput (Eq. 21 in paper).
        G_tilde = throughput

        Args:
            throughput: Sensor throughput in bits/s (T_{ijk_x_tilde})
            flying_energy: Not used in QTDU
            hovering_energy: Not used in QTDU

        Returns:
            Reward value (throughput)
        """
        return throughput

    def run_episode(self, env):
        """
        运行QTDU单轮训练 - Algorithm 2

        Algorithm 2步骤:
        1. UAV物理巡航 (Definition 1)
        2. 返回初始spot m_x
        3. Q-learning数据收集循环，奖励使用公式(21)吞吐量
        """
        # Reset environment
        state = env.reset()
        grid_id, height_idx, height = state

        # Step 1: UAV物理巡航 (Definition 1)
        # UAV飞到所有N个spot的所有n_H高度配置
        env.uav_cruise()

        # Step 2: 返回初始spot
        initial_grid_id, initial_height_idx = self.get_episode_initial_state(env)
        env.move_uav(initial_grid_id, initial_height_idx)
        if not getattr(self.config, 'COUNT_CRUISE_IN_METRICS', False):
            env.uav.start_mission()
            env.step_count = 0
        grid_id, height_idx = initial_grid_id, initial_height_idx

        total_reward = 0
        step_count = 0
        episode_data = []

        # Step 3: Q-learning数据收集循环
        while not env.is_done() and step_count < self.config.MAX_STEPS_PER_EPISODE:
            state_key = self.get_state_key(grid_id, height_idx)

            # Select action using epsilon-greedy (Eq. 24)
            if step_count == 0:
                action = self.get_episode_initial_action(env)
            else:
                action = None
            if action is None:
                action = self.select_action(state_key, env)
            target_grid_id, target_height_idx, sensor_grid_id, sensor_idx = action

            # Get current and target positions
            current_grid = env.grids[grid_id]
            target_grid = env.grids[target_grid_id]
            target_height = env.hovering_heights[target_height_idx]

            # Calculate flying energy before moving
            distance = np.sqrt(
                (current_grid.center[0] - target_grid.center[0])**2 +
                (current_grid.center[1] - target_grid.center[1])**2 +
                (env.hovering_heights[height_idx] - target_height)**2
            )
            flying_energy = self.flying_power * distance
            hovering_energy = self.hovering_power * self.service_time

            # Move UAV to target spot and height
            env.move_uav(target_grid_id, target_height_idx)

            # Serve the specific sensor designated by the action
            sensor = self.get_sensor_from_action(env, action)
            hovering_energy = self.hovering_power * self.service_time

            # Safety check: verify sensor is detectable at target position
            if sensor is not None and not self.is_action_valid(env, action):
                sensor = None

            if sensor is not None and sensor.cached_data > 0:
                data_collected, throughput = env.serve_sensor(
                    sensor, target_grid_id, target_height_idx
                )
            else:
                data_collected = 0
                throughput = 0

            # Calculate reward (throughput)
            reward = self.calculate_reward(throughput, flying_energy, hovering_energy)
            total_reward += reward

            # Update Q-table (Eq. 22)
            next_state = env.get_state()
            next_state_key = self.get_state_key(next_state[0], next_state[1])
            self.update(state_key, action, reward, next_state_key, env)

            grid_id, height_idx, height = next_state
            step_count += 1

            episode_data.append({
                'step': step_count,
                'grid': target_grid_id,
                'height': target_height,
                'sensor_grid': sensor_grid_id,
                'sensor_idx': sensor_idx,
                'data': data_collected,
                'throughput': throughput,
                'energy': flying_energy + hovering_energy,
                'reward': reward
            })

        metrics = env.get_performance_metrics()
        metrics['total_reward'] = total_reward
        metrics['steps'] = step_count
        metrics['episode_data'] = episode_data

        return metrics

    def evaluate(self, env, n_episodes=5, greedy=True):
        """Evaluate with multiple episodes and average."""
        original_epsilon = self.exploration_prob
        if greedy:
            self.exploration_prob = 1.0  # Always exploit

        all_metrics = []
        for _ in range(n_episodes):
            metrics = self.run_episode(env)
            all_metrics.append(metrics)

        self.exploration_prob = original_epsilon

        # Average metrics - 包含所有新的延迟字段
        def safe_mean(key):
            values = [m.get(key, 0) for m in all_metrics]
            return np.mean(values) if values else 0

        avg_metrics = {
            'total_data_collected': safe_mean('total_data_collected'),
            'total_energy_consumed': safe_mean('total_energy_consumed'),
            'energy_efficiency': safe_mean('energy_efficiency'),
            'total_delay': safe_mean('total_delay'),
            'flying_delay': safe_mean('flying_delay'),
            'hovering_delay': safe_mean('hovering_delay'),
            'charging_delay': safe_mean('charging_delay'),
            'charging_count': safe_mean('charging_count'),
            'flying_distance': safe_mean('flying_distance'),
            'hovering_time': safe_mean('hovering_time'),
            'steps': safe_mean('steps'),
            'total_reward': safe_mean('total_reward'),
        }

        return avg_metrics, all_metrics
