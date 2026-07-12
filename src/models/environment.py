"""
Environment model for UAV data collection simulation.
"""

import numpy as np
from .grid import Grid
from .uav import UAV


class Environment:
    """
    Simulation environment for UAV data collection.

    Attributes:
        n_grids: Number of grids (N)
        n_sensors_per_grid: Number of sensors per grid (J)
        n_heights: Number of hovering heights (n_H)
        hovering_heights: List of available hovering heights
        grids: List of Grid objects
        uav: UAV object
        all_sensors: List of all sensors in the environment
        detected_sensors: Dict mapping (grid_id, height_idx) -> list of detectable sensors {U_mx}
    """

    def __init__(self, config):
        """
        Initialize the environment.

        Args:
            config: Configuration object or dictionary
        """
        self.config = config

        # Grid settings (hexagonal honeycomb)
        self.n_grids = config.N
        self.hex_radius = config.HEX_RADIUS
        self.hex_apothem = config.HEX_APOTHEM

        # Sensor settings
        self.n_sensors_per_grid = config.NUM_SENSORS_PER_GRID
        self.data_amount = config.Z
        self.tx_power = config.P_0

        # Height settings
        self.n_heights = config.N_H
        self.hovering_heights = config.HOVERING_HEIGHTS

        # UAV settings
        self.uav_velocity = config.V
        self.uav_flying_power = config.P_V
        self.uav_hovering_power = config.P_S
        self.service_time = config.TAU_0
        self.charging_time = config.TAU_W
        self.charging_energy = config.E_W

        # Create hexagonal grids
        self.grids = []
        for grid_id in range(self.n_grids):
            center = config.get_grid_center(grid_id)
            grid = Grid(
                grid_id=grid_id,
                center=center,
                radius=self.hex_radius,
                num_sensors=self.n_sensors_per_grid,
                data_amount=self.data_amount,
                tx_power=self.tx_power,
                random_seed=config.RANDOM_SEED,
                deployment_style=getattr(config, 'SENSOR_DEPLOYMENT_STYLE', 'random'),
                candidate_count=getattr(config, 'MAX_SENSOR_CANDIDATES', self.n_sensors_per_grid),
                nested_radial_exponent=getattr(config, 'NESTED_RADIAL_EXPONENT', 1.35),
                nested_radial_jitter=getattr(config, 'NESTED_RADIAL_JITTER', 0.03),
            )
            self.grids.append(grid)

        # Collect all sensors
        self.all_sensors = []
        for grid in self.grids:
            self.all_sensors.extend(grid.sensors)

        # Create UAV starting from grid 0 at base height
        initial_grid_center = self.grids[0].center
        initial_height = self.hovering_heights[0]
        self.uav = UAV(
            initial_position=initial_grid_center,
            initial_height=initial_height,
            velocity=self.uav_velocity,
            flying_power=self.uav_flying_power,
            hovering_power=self.uav_hovering_power,
            battery_capacity=getattr(config, 'BATTERY_CAPACITY', None)
        )

        # State tracking
        self.current_grid_id = 0
        self.current_height_idx = 0
        self.step_count = 0
        self.episode_count = 0

        # Detected sensors: U_mx for each (grid, height)
        # Will be populated by uav_cruise()
        self.detected_sensors = {}
        self.serviceable_sensor_ids = set()

        # Per-sensor collected data tracking (beta_ij in paper)
        self.collected_data = {}

        # Reference detection map: (grid_id, height_idx, sensor_id) -> throughput
        # We keep a fixed realization for detecting U_mx so that parameter sweeps
        # remain comparable under the same set of serviceable sensors.
        # The actual service throughput can still be resampled per episode/step to
        # better match the learning setting discussed in the paper.
        self.sensor_throughput_cache = {}
        self.reference_detected_sensor_ids = {}
        self.reference_serviceable_sensor_ids = set()
        self._initialize_reference_channel_map()

    def _get_link_seed(self, grid_id, height_idx, sensor):
        """
        Build a stable per-link random seed.

        Using per-link seeds keeps existing links unchanged when J or n_H grows,
        which makes the parameter sweeps much smoother and more comparable.
        """
        base_seed = int(getattr(self.config, 'RANDOM_SEED', 0))
        sensor_idx = int(getattr(sensor, 'sensor_idx', 0) or 0)
        return (
            base_seed
            + 1_000_003 * (grid_id + 1)
            + 10_007 * (height_idx + 1)
            + 503 * (sensor.grid_id + 1)
            + 31 * (sensor_idx + 1)
        ) % (2**63 - 1)

    def _get_service_link_seed(self, grid_id, height_idx, sensor):
        """Build a deterministic seed for a single service attempt."""
        base_seed = self._get_link_seed(grid_id, height_idx, sensor)
        episode_idx = max(int(self.episode_count) - 1, 0)
        return (
            base_seed
            + 1_299_721 * (episode_idx + 1)
            + 3_577 * (self.step_count + 1)
        ) % (2**63 - 1)

    def _initialize_reference_channel_map(self):
        """
        Build a fixed throughput/detectability map for this environment instance.

        This keeps the set of serviceable sensors identical across training and
        evaluation episodes, and also makes QEDU/QTDU directly comparable under
        the same link conditions for a given random seed.
        """
        from ..channel.channel_model import ChannelModel

        gamma_threshold_linear = getattr(
            self.config,
            'GAMMA_0_LINEAR',
            10 ** (getattr(self.config, 'GAMMA_0', 10) / 10),
        )
        alpha_threshold = getattr(self.config, 'ALPHA_MIN_RAD', np.radians(30))
        self.sensor_throughput_cache = {}
        self.reference_detected_sensor_ids = {}
        self.reference_serviceable_sensor_ids = set()

        for grid_id in range(self.n_grids):
            grid = self.grids[grid_id]
            for height_idx, height in enumerate(self.hovering_heights):
                detected_ids = []
                for sensor in self.all_sensors:
                    link_seed = self._get_link_seed(grid_id, height_idx, sensor)
                    channel = ChannelModel(self.config, rng=np.random.default_rng(link_seed))
                    link_metrics = channel.evaluate_link(sensor, grid.center, height)
                    snr_linear = link_metrics['snr_linear']
                    elevation_ok = link_metrics['elevation_ok']
                    snr_ok = snr_linear >= gamma_threshold_linear

                    if elevation_ok and snr_ok:
                        throughput = self.config.B * np.log2(1 + snr_linear)
                        detected_ids.append(sensor.id)
                        self.reference_serviceable_sensor_ids.add(sensor.id)
                    else:
                        throughput = 0.0

                    self.sensor_throughput_cache[(grid_id, height_idx, sensor.id)] = throughput

                self.reference_detected_sensor_ids[(grid_id, height_idx)] = detected_ids

    def reset(self):
        """Reset the environment for a new episode."""
        # Reset grids and sensors
        for grid in self.grids:
            grid.reset()

        # Reset UAV
        self.uav.reset()

        # Reset state
        self.current_grid_id = 0
        self.current_height_idx = 0
        self.step_count = 0
        self.episode_count += 1

        # Reset collected data tracking
        self.collected_data = {}
        for sensor in self.all_sensors:
            self.collected_data[sensor.id] = 0

        # Restore the fixed paper-style link map for the new episode
        self.serviceable_sensor_ids = set(self.reference_serviceable_sensor_ids)

        return self.get_state()

    def get_state(self):
        """
        Get current state of the environment.

        Returns:
            Tuple (grid_id, height_idx, height)
        """
        return (self.current_grid_id, self.current_height_idx, self.hovering_heights[self.current_height_idx])

    def get_state_key(self):
        """Get state key for Q-table."""
        return (self.current_grid_id, self.current_height_idx)

    def uav_cruise(self):
        """
        UAV物理巡航 - Definition 1
        UAV飞到所有N个spot的所有n_H高度配置，记录满足约束的传感器集合U_mx

        论文要求: UAV实际飞到每个spot和高度组合，检测所有传感器

        Returns:
            Dict mapping (grid_id, height_idx) -> list of detectable sensors {U_mx}
        """
        self.detected_sensors = {}
        self.serviceable_sensor_ids = set(self.reference_serviceable_sensor_ids)

        # 按顺序访问所有spot和高度组合 - UAV物理移动
        for grid_id in range(self.n_grids):
            for height_idx in range(self.n_heights):
                # 物理移动到该位置 (Definition 1要求实际巡航)
                self.move_uav(grid_id, height_idx)

                detectable_ids = self.reference_detected_sensor_ids.get((grid_id, height_idx), [])
                detectable = [sensor for sensor in self.all_sensors if sensor.id in detectable_ids]
                self.detected_sensors[(grid_id, height_idx)] = detectable

        return self.detected_sensors

    def get_detected_sensors(self, grid_id, height_idx):
        """
        Get the set of sensors detected at a given grid and height (U_mx).

        Args:
            grid_id: Grid ID
            height_idx: Height index

        Returns:
            List of detectable sensors
        """
        detectable = self.detected_sensors.get((grid_id, height_idx), [])
        return [
            sensor for sensor in detectable
            if sensor.cached_data > self.config.CONVERGENCE_THRESHOLD
        ]

    def get_total_remaining_data(self):
        """
        Get total remaining data across all sensors.

        Returns:
            Total cached data in bits
        """
        return sum(
            s.cached_data for s in self.all_sensors
            if s.id in self.serviceable_sensor_ids
        )

    def get_sensor_with_least_data(self):
        """
        Get the sensor with the least collected data (for exploration strategy, Eq. 14).
        Returns the sensor that has been least served (min beta_ij).

        Returns:
            Sensor with minimum collected data among unserved, or None if all served
        """
        unserved = [
            s for s in self.all_sensors
            if s.id in self.serviceable_sensor_ids
            and s.cached_data > self.config.CONVERGENCE_THRESHOLD
        ]
        if not unserved:
            return None
        # Find sensor with least collected data (beta_ij)
        return min(unserved, key=lambda s: self.collected_data.get(s.id, 0))

    def move_uav(self, target_grid_id, target_height_idx):
        """
        Move UAV to a new grid and height.

        Args:
            target_grid_id: Target grid ID
            target_height_idx: Index of target height in hovering_heights

        Returns:
            Energy consumed for flying
        """
        target_grid = self.grids[target_grid_id]
        target_height = self.hovering_heights[target_height_idx]

        energy_consumed = self.uav.move_to(target_grid.center, target_height)

        self.current_grid_id = target_grid_id
        self.current_height_idx = target_height_idx

        return energy_consumed

    def serve_sensor(self, sensor, grid_id, height_idx):
        """
        Serve a specific sensor from the UAV's current hovering position.
        This implements the paper's single-sensor-per-time-slot model.

        The UAV is positioned at grid_id's center with height_idx.
        It collects data from exactly ONE specified sensor.

        Args:
            sensor: Sensor object to serve
            grid_id: Grid ID where UAV is hovering
            height_idx: Height index

        Returns:
            Tuple of (data_collected_bits, throughput_bps)
        """
        from ..channel.channel_model import ChannelModel

        grid = self.grids[grid_id]
        height = self.hovering_heights[height_idx]
        uav_position = grid.center

        if sensor.cached_data <= 0:
            return 0, 0

        cache_key = (grid_id, height_idx, sensor.id)
        if getattr(self.config, 'USE_FIXED_SERVICE_THROUGHPUT', False) and cache_key in self.sensor_throughput_cache:
            throughput = self.sensor_throughput_cache[cache_key]
        else:
            service_seed = self._get_service_link_seed(grid_id, height_idx, sensor)
            channel = ChannelModel(self.config, rng=np.random.default_rng(service_seed))
            throughput = channel.calculate_throughput(sensor, uav_position, height)

        # Collect data (limited by throughput * service_time or remaining cached data)
        data_to_collect = min(sensor.cached_data, throughput * self.service_time)
        sensor.cached_data -= data_to_collect
        if sensor.cached_data <= self.config.CONVERGENCE_THRESHOLD:
            sensor.is_served = True

        # Update tracking
        self.collected_data[sensor.id] = self.collected_data.get(sensor.id, 0) + data_to_collect
        self.uav.collect_data(data_to_collect)

        # Update UAV hovering energy
        self.uav.hover_and_serve(self.service_time)
        self.step_count += 1

        return data_to_collect, throughput

    def charge_uav(self, grid_id):
        """
        Charge UAV at a grid's wireless charger.

        Args:
            grid_id: Grid ID with charger

        Returns:
            Energy obtained from charging
        """
        if self.grids[grid_id].has_charger:
            return self.uav.charge(self.charging_energy, self.charging_time)
        return 0

    def ensure_uav_charged(self, estimated_energy_needed):
        """
        Ensure UAV has enough energy for the next operation.
        Charge repeatedly at current spot if necessary.

        Args:
            estimated_energy_needed: Estimated energy required in Joules

        Returns:
            True if UAV has sufficient energy after charging
        """
        while self.uav.needs_charging(estimated_energy_needed):
            if not self.grids[self.current_grid_id].has_charger:
                return False
            self.charge_uav(self.current_grid_id)
        return True

    def is_done(self):
        """
        Check if data collection is complete.

        According to the paper, convergence condition is:
        |beta_ij - Z| > delta, i.e., each sensor's remaining data should be <= delta

        Returns:
            True if all sensors' data is collected (each within threshold)
        """
        for sensor in self.all_sensors:
            if sensor.id not in self.serviceable_sensor_ids:
                continue
            if sensor.cached_data > self.config.CONVERGENCE_THRESHOLD:
                return False
        return True

    def get_performance_metrics(self):
        """
        计算性能指标
        论文公式(19): D = Στ_f + τ_w × ⌈ΣE_t / E_w⌉

        Returns:
            Dictionary with performance metrics
        """
        total_data = self.uav.total_data_collected
        total_energy = self.uav.total_energy_consumed

        # 飞行延迟: τ_f = distance / velocity
        flying_delay = self.uav.total_flying_distance / self.uav.velocity

        # 论文中单独记录的悬停服务时间（不并入公式(19)的总时延）
        hovering_delay = self.uav.hovering_time

        # 论文公式(19): charging_count = ceil(sum(E_t) / E_w)
        charging_count = int(np.ceil(total_energy / self.charging_energy)) if total_energy > 0 else 0
        charging_delay = charging_count * self.charging_time

        # 总延迟: D = Στ_f + τ_w × ⌈ΣE_t / E_w⌉
        total_delay = flying_delay + charging_delay

        # 能效 (bits per Joule)
        energy_efficiency = total_data / total_energy if total_energy > 0 else 0

        return {
            'total_data_collected': total_data,
            'total_energy_consumed': total_energy,
            'total_delay': total_delay,
            'flying_delay': flying_delay,
            'hovering_delay': hovering_delay,
            'charging_delay': charging_delay,
            'charging_count': charging_count,
            'energy_efficiency': energy_efficiency,
            'flying_distance': self.uav.total_flying_distance,
            'hovering_time': self.uav.hovering_time,
            'steps': self.step_count
        }

    def __repr__(self):
        return (f"Environment(grids={self.n_grids}, sensors={len(self.all_sensors)}, "
                f"uav={self.uav})")
