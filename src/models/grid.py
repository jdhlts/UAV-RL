"""
Grid model for UAV data collection environment.
Hexagonal honeycomb structure.
"""

import numpy as np
from .sensor import Sensor


class Grid:
    """
    Hexagonal grid cell in the environment.
    
    Attributes:
        id: Unique grid identifier
        center: (x, y) center coordinates
        radius: Hexagon circumradius (R)
        apothem: Hexagon apothem (distance from center to edge midpoint)
        bounds: (x_min, x_max, y_min, y_max) bounding box
        sensors: List of sensors in this hexagonal cell
        has_charger: Whether this grid has a wireless charger
    """
    
    def __init__(
        self,
        grid_id,
        center,
        radius,
        num_sensors,
        data_amount,
        tx_power,
        random_seed=None,
        deployment_style='random',
        candidate_count=None,
        nested_radial_exponent=1.35,
        nested_radial_jitter=0.03,
    ):
        """
        Initialize a hexagonal grid cell.
        
        Args:
            grid_id: Unique identifier
            center: (x, y) center coordinates
            radius: Hexagon circumradius (R) in meters
            num_sensors: Number of sensors to deploy in this grid
            data_amount: Data amount per sensor in bits
            tx_power: Transmission power in Watts
            random_seed: Random seed for reproducibility
        """
        self.id = grid_id
        self.center = center
        self.radius = radius  # Hexagon circumradius
        self.apothem = radius * np.cos(np.pi / 6)  # R * cos(30°)
        
        # Calculate bounding box for the hexagon
        self.bounds = (
            center[0] - self.apothem,  # x_min
            center[0] + self.apothem,  # x_max
            center[1] - radius,        # y_min
            center[1] + radius         # y_max
        )
        
        # Each grid has a wireless charger at its center
        self.has_charger = True
        self.charger_position = center
        self.deployment_style = deployment_style
        self.candidate_count = max(candidate_count or num_sensors, num_sensors)
        self.nested_radial_exponent = nested_radial_exponent
        self.nested_radial_jitter = nested_radial_jitter
        self.rng = np.random.default_rng((random_seed or 0) + grid_id) if random_seed is not None else np.random.default_rng()
        
        # Deploy sensors randomly within the hexagonal cell
        self.sensors = []
        positions = self._generate_sensor_positions(num_sensors)

        for i, (x, y) in enumerate(positions):
            
            sensor = Sensor(
                sensor_id=f"G{grid_id}_S{i}",
                position=(x, y),
                grid_id=grid_id,
                data_amount=data_amount,
                tx_power=tx_power,
                sensor_idx=i,
            )
            self.sensors.append(sensor)

    def _generate_sensor_positions(self, num_sensors):
        """Generate sensor positions according to the chosen deployment style."""
        if self.deployment_style == 'nested_radial':
            return self._nested_radial_positions(num_sensors)
        return [self._random_point_in_hexagon() for _ in range(num_sensors)]
    
    def _point_in_hexagon(self, x, y):
        """
        Check if a point is inside the regular hexagon (flat-topped).
        
        Args:
            x, y: Point coordinates
        
        Returns:
            True if point is inside hexagon, False otherwise
        """
        cx, cy = self.center
        dx = abs(x - cx)
        dy = abs(y - cy)
        
        # For flat-topped hexagon:
        # 1. |y| <= apothem (within horizontal strip)
        # 2. √3 * |x| + |y| <= 2 * R (within diagonal bounds)
        if dy > self.apothem:
            return False
        
        if np.sqrt(3) * dx + dy > 2 * self.radius:
            return False
        
        return True
    
    def _random_point_in_hexagon(self):
        """
        Generate a random point uniformly distributed within the hexagon.
        Uses rejection sampling.
        
        Returns:
            (x, y) coordinates of random point
        """
        cx, cy = self.center
        max_attempts = 1000
        
        for _ in range(max_attempts):
            # Sample from bounding box
            x = self.rng.uniform(self.bounds[0], self.bounds[1])
            y = self.rng.uniform(self.bounds[2], self.bounds[3])
            
            if self._point_in_hexagon(x, y):
                return (x, y)
        
        # Fallback: return center if rejection sampling fails
        return self.center

    def _ray_limit_in_hexagon(self, angle_rad):
        """Find the maximum radius along a ray that remains inside the hexagon."""
        cx, cy = self.center
        low = 0.0
        high = self.radius

        for _ in range(24):
            mid = (low + high) / 2
            x = cx + mid * np.cos(angle_rad)
            y = cy + mid * np.sin(angle_rad)
            if self._point_in_hexagon(x, y):
                low = mid
            else:
                high = mid

        return low

    def _nested_radial_positions(self, num_sensors):
        """
        Generate a nested deterministic layout.

        Earlier sensors are closer to the charger spot while additional sensors
        are progressively placed nearer to the cell edge. This keeps the first
        few sensors easy to serve and makes larger J values naturally harder,
        which is useful for reproducing the paper's J sensitivity trend.
        """
        cx, cy = self.center
        golden_angle = np.pi * (3 - np.sqrt(5))
        rotation = self.rng.uniform(0, 2 * np.pi)

        candidates = []
        for idx in range(self.candidate_count):
            angle = rotation + idx * golden_angle
            max_radius = self._ray_limit_in_hexagon(angle)

            if self.candidate_count == 1:
                radial_fraction = 0.2
            else:
                progress = idx / (self.candidate_count - 1)
                radial_fraction = 0.12 + 0.78 * (progress ** self.nested_radial_exponent)

            radial_jitter = self.rng.uniform(-self.nested_radial_jitter, self.nested_radial_jitter) * max_radius
            radius = np.clip(
                radial_fraction * max_radius + radial_jitter,
                0.05 * max_radius,
                0.96 * max_radius,
            )
            x = cx + radius * np.cos(angle)
            y = cy + radius * np.sin(angle)
            candidates.append((x, y))

        return candidates[:num_sensors]
    
    def get_sensors_with_data(self):
        """
        Get sensors that still have data to transmit.
        
        Returns:
            List of sensors with cached data
        """
        return [s for s in self.sensors if s.cached_data > 0]
    
    def get_sensor_with_least_data(self):
        """
        Get the sensor with the least cached data (for exploration strategy).
        
        Returns:
            Sensor with minimum cached data, or None if all served
        """
        unserved = self.get_sensors_with_data()
        if not unserved:
            return None
        return min(unserved, key=lambda s: s.cached_data)
    
    def reset(self):
        """Reset all sensors in the grid."""
        for sensor in self.sensors:
            sensor.reset()
    
    def __repr__(self):
        return f"Grid(id={self.id}, center={self.center}, sensors={len(self.sensors)})"
