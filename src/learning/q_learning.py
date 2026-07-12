"""
Base Q-learning implementation for UAV data collection.

Paper reference:
- State: (grid_id, height_idx) -> m_x
- Action: a_{m_x -> k_x_tilde}^{ij} = (target_grid, target_height, sensor_grid, sensor_idx)
- Action space size: N * n_H * N * J
"""

import numpy as np
from collections import defaultdict


class QLearning:
    """
    Base Q-learning algorithm for UAV path planning.

    State: (grid_id, height_idx)
    Action: (target_grid_id, target_height_idx, sensor_grid_id, sensor_idx)
    """

    def __init__(self, config, n_grids, n_heights, n_sensors_per_grid):
        """
        Initialize Q-learning.

        Args:
            config: Configuration object
            n_grids: Number of grids (N)
            n_heights: Number of hovering heights (n_H)
            n_sensors_per_grid: Number of sensors per grid (J)
        """
        self.config = config
        self.n_grids = n_grids
        self.n_heights = n_heights
        self.n_sensors_per_grid = n_sensors_per_grid
        self.learning_rate = config.PSI
        self.discount_factor = config.DELTA
        self.exploration_prob = config.XI

        # Q-table: dictionary mapping (state, action) -> Q-value
        self.q_table = defaultdict(float)

        # Statistics
        self.episode_rewards = []
        self.episode_lengths = []

    def get_state_key(self, grid_id, height_idx):
        """Get state representation."""
        return (grid_id, height_idx)

    def get_action_key(self, target_grid_id, target_height_idx, sensor_grid_id, sensor_idx):
        """
        Get action representation.

        Action a_{m_x -> k_x_tilde}^{ij}:
        - target_grid_id: k (spot to fly to)
        - target_height_idx: x_tilde (height at target spot)
        - sensor_grid_id: i (grid where sensor j is located)
        - sensor_idx: j (sensor index in grid i)
        """
        return (target_grid_id, target_height_idx, sensor_grid_id, sensor_idx)

    def get_q_value(self, state, action):
        """Get Q-value for a state-action pair."""
        return self.q_table[(state, action)]

    def set_q_value(self, state, action, value):
        """Set Q-value for a state-action pair."""
        self.q_table[(state, action)] = value

    def _get_episode_rng(self, env, salt=0):
        """Build a deterministic per-episode RNG for paper-style randomization."""
        base_seed = int(getattr(self.config, 'RANDOM_SEED', 0))
        episode_idx = max(int(getattr(env, 'episode_count', 1)) - 1, 0)
        episode_seed = (
            base_seed
            + 1_000_003 * (episode_idx + 1)
            + int(salt)
        ) % (2**63 - 1)
        return np.random.default_rng(episode_seed)

    def get_episode_initial_state(self, env):
        """
        Choose the initial spot m_x after the detection cruise.

        The paper describes the mission as starting from an arbitrary location.
        We therefore allow deterministic per-episode randomization while keeping
        a fixed default start for ablation and debugging.
        """
        if getattr(self.config, 'RANDOM_INITIAL_STATE', False):
            candidate_states = [
                (grid_id, height_idx)
                for grid_id in range(self.n_grids)
                for height_idx in range(self.n_heights)
            ]
            rng = self._get_episode_rng(env, salt=17)
            choice_idx = int(rng.integers(0, len(candidate_states)))
            return candidate_states[choice_idx]

        initial_grid_id = int(getattr(self.config, 'INITIAL_GRID_ID', 0))
        initial_height_idx = int(getattr(self.config, 'INITIAL_HEIGHT_IDX', 0))
        return initial_grid_id, initial_height_idx

    def get_sensor_from_action(self, env, action):
        """
        Get the sensor object corresponding to an action.

        Args:
            env: Environment object
            action: Action tuple (target_grid, target_height, sensor_grid, sensor_idx)

        Returns:
            Sensor object, or None if invalid
        """
        _, _, sensor_grid_id, sensor_idx = action
        grid = env.grids[sensor_grid_id]
        if 0 <= sensor_idx < len(grid.sensors):
            return grid.sensors[sensor_idx]
        return None

    def is_action_valid(self, env, action):
        """
        Check if an action is valid: the sensor must be detectable at the target position.
        Action a_{m_x -> k_x_tilde}^{ij} is valid only if sensor j in grid i
        belongs to U_{k_x_tilde} (detectable sensors at target grid/height).

        Args:
            env: Environment object
            action: Action tuple (target_grid, target_height, sensor_grid, sensor_idx)

        Returns:
            True if action is valid
        """
        target_grid_id, target_height_idx, sensor_grid_id, sensor_idx = action
        grid = env.grids[sensor_grid_id]
        if not (0 <= sensor_idx < len(grid.sensors)):
            return False
        sensor = grid.sensors[sensor_idx]
        if sensor.cached_data <= self.config.CONVERGENCE_THRESHOLD:
            return False
        if sensor.id not in env.serviceable_sensor_ids:
            return False
        detected = env.get_detected_sensors(target_grid_id, target_height_idx)
        return sensor in detected

    def get_valid_actions(self, env):
        """Enumerate all currently valid actions."""
        valid_actions = []
        for target_grid in range(self.n_grids):
            for target_height in range(self.n_heights):
                for sensor_grid in range(self.n_grids):
                    for sensor_idx in range(self.n_sensors_per_grid):
                        action = self.get_action_key(target_grid, target_height, sensor_grid, sensor_idx)
                        if self.is_action_valid(env, action):
                            valid_actions.append(action)
        return valid_actions

    def get_all_actions(self):
        """
        Generate all possible actions.
        Action space: N * n_H * N * J

        Returns:
            List of all possible action tuples
        """
        actions = []
        for target_grid in range(self.n_grids):
            for target_height in range(self.n_heights):
                for sensor_grid in range(self.n_grids):
                    for sensor_idx in range(self.n_sensors_per_grid):
                        actions.append((target_grid, target_height, sensor_grid, sensor_idx))
        return actions

    def get_best_action(self, state, env):
        """
        Get the best action for a given state (exploitation).
        A_t = argmax_{Ã_t} Q(m_x, Ã_t)
        Only considers valid actions where the sensor is detectable at the target position.

        The paper initializes Q-table as an empty table. To stay close to that
        behavior, exploitation should rely on actions that have already been
        learned/updated for the current state instead of treating every unseen
        action as an equally good zero-valued candidate.

        Args:
            state: Current state (grid_id, height_idx)
            env: Environment object

        Returns:
            Best action tuple
        """
        best_q = -float('inf')
        best_actions = []

        for target_grid in range(self.n_grids):
            for target_height in range(self.n_heights):
                for sensor_grid in range(self.n_grids):
                    for sensor_idx in range(self.n_sensors_per_grid):
                        action = self.get_action_key(target_grid, target_height, sensor_grid, sensor_idx)
                        if not self.is_action_valid(env, action):
                            continue
                        q_value = self.q_table.get((state, action))
                        if q_value is None:
                            continue
                        if q_value > best_q:
                            best_q = q_value
                            best_actions = [action]
                        elif q_value == best_q:
                            best_actions.append(action)

        if best_actions:
            choice_idx = np.random.randint(0, len(best_actions))
            return best_actions[choice_idx]

        # When the current state has not been sufficiently learned yet, the
        # paper's Q-table-based branch still follows the current table instead
        # of switching to the 1-xi guided exploration rule. We therefore use an
        # unguided valid action here rather than the least-data heuristic.
        return self._random_action(env)

    def _random_action(self, env=None, max_attempts=100, rng=None):
        """Generate a random valid action if possible."""
        if env is not None:
            valid_actions = self.get_valid_actions(env)
            if valid_actions:
                if rng is None:
                    choice_idx = np.random.randint(0, len(valid_actions))
                else:
                    choice_idx = int(rng.integers(0, len(valid_actions)))
                return valid_actions[choice_idx]
            for _ in range(max_attempts):
                target_grid = np.random.randint(0, self.n_grids)
                target_height = np.random.randint(0, self.n_heights)
                sensor_grid = np.random.randint(0, self.n_grids)
                sensor_idx = np.random.randint(0, self.n_sensors_per_grid)
                action = self.get_action_key(target_grid, target_height, sensor_grid, sensor_idx)
                if self.is_action_valid(env, action):
                    return action
        # Fallback to completely random action
        target_grid = np.random.randint(0, self.n_grids)
        target_height = np.random.randint(0, self.n_heights)
        sensor_grid = np.random.randint(0, self.n_grids)
        sensor_idx = np.random.randint(0, self.n_sensors_per_grid)
        return self.get_action_key(target_grid, target_height, sensor_grid, sensor_idx)

    def get_episode_initial_action(self, env):
        """Use a deterministic random action for the first learning step if enabled."""
        if not getattr(self.config, 'RANDOM_INITIAL_ACTION', False):
            return None
        rng = self._get_episode_rng(env, salt=31)
        return self._random_action(env, rng=rng)

    def select_action(self, state, env, phi=None):
        """
        Select action using epsilon-greedy policy (Eq. 16 in paper).

        Paper:
        - phi < xi: exploitation via Q-table (Eq. 13)
        - phi >= xi: predetermined manner — service sensor with least data,
                     then choose best spot/height for that sensor (Eq. 14-15)

        Args:
            state: Current state
            env: Environment object
            phi: Random number [0, 1], if None generates randomly

        Returns:
            Selected action tuple
        """
        if phi is None:
            phi = np.random.random()

        if phi < self.exploration_prob:
            # Exploitation: Choose best action based on Q-table
            return self.get_best_action(state, env)
        else:
            # Exploration: Service sensor with least cached data (Eq. 14)
            # Then choose best spot/height for that sensor (Eq. 15)
            return self._exploration_action_least_data(state, env)

    def _exploration_action_least_data(self, state, env):
        """
        Exploration strategy from paper (Eq. 14-15):
        1. Find sensor with least collected data: <i,j> = argmin(beta_ij)
        2. Find best spot/height for serving that sensor:
           k_x_tilde = argmax_{k,x_tilde} Q(m_x, a_{m_x -> k_x_tilde}^{ij})
        Only considers target positions where the sensor is detectable.

        Args:
            state: Current state (grid_id, height_idx)
            env: Environment object

        Returns:
            Action tuple
        """
        sensor = env.get_sensor_with_least_data()
        if sensor is None:
            # All sensors served, choose random action
            return self._random_action(env)

        # Determine <i,j> indices
        sensor_grid_id = sensor.grid_id
        sensor_idx = env.grids[sensor_grid_id].sensors.index(sensor)

        # Find best (k, x_tilde) for this sensor (Eq. 15), only valid positions.
        # When the Q-table has no entry yet, the paper leaves the action as
        # random or predetermined; random tie-breaking avoids scan-order bias.
        best_q = -float('inf')
        best_actions = []
        unseen_valid_actions = []

        for target_grid in range(self.n_grids):
            for target_height in range(self.n_heights):
                action = self.get_action_key(target_grid, target_height, sensor_grid_id, sensor_idx)
                if not self.is_action_valid(env, action):
                    continue
                q_value = self.q_table.get((state, action))
                if q_value is None:
                    unseen_valid_actions.append(action)
                    continue
                if q_value > best_q:
                    best_q = q_value
                    best_actions = [action]
                elif q_value == best_q:
                    best_actions.append(action)

        if best_actions:
            choice_idx = np.random.randint(0, len(best_actions))
            return best_actions[choice_idx]

        if unseen_valid_actions:
            choice_idx = np.random.randint(0, len(unseen_valid_actions))
            return unseen_valid_actions[choice_idx]

        # Fallback: find any valid target for this sensor
        for target_grid in range(self.n_grids):
            for target_height in range(self.n_heights):
                action = self.get_action_key(target_grid, target_height, sensor_grid_id, sensor_idx)
                if self.is_action_valid(env, action):
                    return action
        return self._random_action(env)

        

    def update(self, state, action, reward, next_state, env):
        """
        Q值更新 - 论文公式(12)
        论文设置ψ=1，完全替换模式
        Q(S_t, A_t) ← G + δ × max Q(S_t+1, a')

        Paper: "we set ψ=1, which means that the UAV learns very quickly"

        Args:
            state: Current state
            action: Taken action
            reward: Received reward (G)
            next_state: Next state
            env: Environment object
        """
        # 找max Q(s', a')
        max_next_q = self._get_max_q_for_state(next_state, env)

        # 论文ψ=1: 完全替换，不考虑历史Q值
        # 公式(12): Q ← G + δ × max Q'
        new_q = reward + self.discount_factor * max_next_q

        self.set_q_value(state, action, new_q)

    def _get_max_q_for_state(self, state, env):
        """
        获取某状态的最大Q值 (只考虑有效动作)

        Args:
            state: State tuple (grid_id, height_idx)
            env: Environment object

        Returns:
            Maximum Q-value for the state
        """
        max_q = 0
        for target_grid in range(self.n_grids):
            for target_height in range(self.n_heights):
                for sensor_grid in range(self.n_grids):
                    for sensor_idx in range(self.n_sensors_per_grid):
                        action = self.get_action_key(target_grid, target_height, sensor_grid, sensor_idx)
                        if not self.is_action_valid(env, action):
                            continue
                        q_val = self.get_q_value(state, action)
                        max_q = max(max_q, q_val)
        return max_q

    def calculate_reward(self, env, sensor, throughput, flying_energy, hovering_energy):
        """
        Calculate reward (to be implemented by subclasses).

        Args:
            env: Environment object
            sensor: Served sensor
            throughput: Throughput of the served sensor (bits/s)
            flying_energy: Energy consumed for flying
            hovering_energy: Energy consumed for hovering

        Returns:
            Reward value
        """
        raise NotImplementedError("Subclasses must implement calculate_reward")

    def run_episode(self, env):
        """
        Run a single episode.

        Args:
            env: Environment object

        Returns:
            Episode metrics
        """
        raise NotImplementedError("Subclasses must implement run_episode")

    def train(self, env, n_episodes):
        """
        Train the Q-learning agent.

        Args:
            env: Environment object
            n_episodes: Number of episodes to train

        Returns:
            Training history
        """
        history = {
            'rewards': [],
            'data_collected': [],
            'energy_consumed': [],
            'steps': []
        }

        for episode in range(n_episodes):
            metrics = self.run_episode(env)
            history['rewards'].append(metrics['total_reward'])
            history['data_collected'].append(metrics['total_data_collected'])
            history['energy_consumed'].append(metrics['total_energy_consumed'])
            history['steps'].append(metrics['steps'])

            if (episode + 1) % 10 == 0:
                print(f"Episode {episode + 1}/{n_episodes}: "
                      f"Data={metrics['total_data_collected']:.0f}, "
                      f"Energy={metrics['total_energy_consumed']:.0f}, "
                      f"Steps={metrics['steps']}")

        return history
