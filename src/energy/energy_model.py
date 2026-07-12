"""
Energy model for UAV data collection.
"""

import numpy as np


class EnergyModel:
    """
    Energy consumption model for UAV.
    
    Models:
    - Flying energy consumption
    - Hovering energy consumption
    - Wireless charging
    """
    
    def __init__(self, config):
        """
        Initialize energy model.
        
        Args:
            config: Configuration object
        """
        self.flying_power = config.P_V  # W/(m/s)
        self.hovering_power = config.P_S  # W
        self.uav_velocity = config.V  # m/s
        self.service_time = config.TAU_0  # s
        self.charging_time = config.TAU_W  # s
        self.charging_energy = config.E_W  # J
        
    def calculate_flying_energy(self, distance):
        """
        Calculate energy consumed during flying.
        E_flying = P_v * distance
        
        Args:
            distance: Flying distance in meters
        
        Returns:
            Energy in Joules
        """
        return self.flying_power * distance
    
    def calculate_flying_time(self, distance):
        """
        Calculate time spent flying.
        tau_flying = distance / velocity
        
        Args:
            distance: Flying distance in meters
        
        Returns:
            Time in seconds
        """
        return distance / self.uav_velocity
    
    def calculate_hovering_energy(self, time):
        """
        Calculate energy consumed during hovering.
        E_hovering = P_s * time
        
        Args:
            time: Hovering time in seconds
        
        Returns:
            Energy in Joules
        """
        return self.hovering_power * time
    
    def calculate_total_energy(self, flying_distance, hovering_time):
        """
        Calculate total energy consumption.
        E_total = E_flying + E_hovering
        
        Args:
            flying_distance: Total flying distance in meters
            hovering_time: Total hovering time in seconds
        
        Returns:
            Total energy in Joules
        """
        flying_energy = self.calculate_flying_energy(flying_distance)
        hovering_energy = self.calculate_hovering_energy(hovering_time)
        return flying_energy + hovering_energy
    
    def calculate_energy_efficiency(self, data_collected, flying_distance, hovering_time):
        """
        Calculate energy efficiency.
        W = data_collected / total_energy (bits/Joule)
        
        Args:
            data_collected: Total data collected in bits
            flying_distance: Total flying distance in meters
            hovering_time: Total hovering time in seconds
        
        Returns:
            Energy efficiency in bits/Joule
        """
        total_energy = self.calculate_total_energy(flying_distance, hovering_time)
        if total_energy <= 0:
            return 0
        return data_collected / total_energy
    
    def calculate_total_delay(self, flying_distance, hovering_time, charging_count):
        """
        Calculate total data collection delay.
        D = flying_time + charging_time, matching Eq. (19).
        
        Args:
            flying_distance: Total flying distance in meters
            hovering_time: Kept for API compatibility; not included in Eq. (19)
            charging_count: Number of charging operations
        
        Returns:
            Total delay in seconds
        """
        flying_time = self.calculate_flying_time(flying_distance)
        charging_time = charging_count * self.charging_time
        return flying_time + charging_time
