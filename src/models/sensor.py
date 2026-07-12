"""
Sensor node model for UAV data collection.
"""

import numpy as np


class Sensor:
    """
    Sensor node in the wireless sensor network.
    
    Attributes:
        id: Unique sensor identifier
        position: (x, y) coordinates in meters
        grid_id: ID of the grid where the sensor is located
        data_amount: Amount of data to transmit in bits
        cached_data: Current cached data amount in bits
        tx_power: Transmission power in Watts
        is_served: Whether the sensor has been served
    """
    
    def __init__(self, sensor_id, position, grid_id, data_amount, tx_power, sensor_idx=None):
        """
        Initialize a sensor node.
        
        Args:
            sensor_id: Unique identifier
            position: (x, y) tuple of coordinates
            grid_id: Grid ID where sensor is located
            data_amount: Data amount in bits
            tx_power: Transmission power in Watts
            sensor_idx: Per-grid sensor index for reproducible link sampling
        """
        self.id = sensor_id
        self.position = position
        self.grid_id = grid_id
        self.sensor_idx = sensor_idx
        self.data_amount = data_amount
        self.cached_data = data_amount  # Initially all data is cached
        self.tx_power = tx_power
        self.is_served = False
        
    def reset(self):
        """Reset sensor state for new episode."""
        self.cached_data = self.data_amount
        self.is_served = False
        
    def collect_data(self):
        """
        Collect all cached data from the sensor.
        
        Returns:
            Amount of data collected in bits
        """
        collected = self.cached_data
        self.cached_data = 0
        self.is_served = True
        return collected
    
    def get_elevation_angle(self, uav_position, uav_height):
        """
        Calculate elevation angle from sensor to UAV.
        
        Args:
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
        
        Returns:
            Elevation angle in radians
        """
        horizontal_dist = np.sqrt(
            (self.position[0] - uav_position[0])**2 + 
            (self.position[1] - uav_position[1])**2
        )
        vertical_dist = uav_height  # Sensor is at ground level (height=0)
        
        if horizontal_dist == 0:
            return np.pi / 2  # 90 degrees
        
        return np.arctan(vertical_dist / horizontal_dist)
    
    def check_snr_constraint(self, snr_db, threshold_db=10.0):
        """
        Check if SNR constraint is satisfied.
        
        Args:
            snr_db: SNR in dB
            threshold_db: Required SNR threshold in dB
        
        Returns:
            True if SNR >= threshold
        """
        return snr_db >= threshold_db
    
    def check_elevation_constraint(self, uav_position, uav_height, min_elevation_rad=np.radians(30)):
        """
        Check if elevation angle constraint is satisfied.
        
        Args:
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
            min_elevation_rad: Required minimum elevation angle in radians
        
        Returns:
            True if elevation angle >= threshold
        """
        elevation_rad = self.get_elevation_angle(uav_position, uav_height)
        return elevation_rad >= min_elevation_rad
    
    def __repr__(self):
        return f"Sensor(id={self.id}, grid={self.grid_id}, pos={self.position}, cached={self.cached_data:.0f})"
