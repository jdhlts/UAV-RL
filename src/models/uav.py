"""
UAV (Unmanned Aerial Vehicle) model.
"""

import numpy as np


class UAV:
    """
    UAV for data collection in wireless sensor networks.

    Attributes:
        position: Current (x, y) position
        height: Current hovering height in meters
        energy: Current battery energy in Joules
        velocity: Flying speed in m/s
        trajectory: List of visited positions
        total_data_collected: Total data collected in bits
        total_energy_consumed: Total energy consumed in Joules
        total_flying_distance: Total flying distance in meters
        hovering_time: Total hovering time in seconds
    """

    def __init__(self, initial_position, initial_height,
                 velocity=10, flying_power=100, hovering_power=500,
                 battery_capacity=None):
        """
        Initialize UAV.

        Args:
            initial_position: (x, y) starting position
            initial_height: Initial hovering height in meters
            velocity: Flying speed in m/s
            flying_power: Power consumption per unit distance in W/(m/s)
            hovering_power: Hovering power in Watts
            battery_capacity: Battery capacity in Joules (None for infinite)
        """
        self.initial_position = initial_position
        self.initial_height = initial_height
        self.position = initial_position
        self.height = initial_height
        self.velocity = velocity
        self.flying_power = flying_power
        self.hovering_power = hovering_power
        self.battery_capacity = battery_capacity

        # Battery tracking
        if battery_capacity is not None:
            self.current_energy = battery_capacity
        else:
            self.current_energy = float('inf')

        # Tracking metrics
        self.trajectory = [(initial_position, initial_height)]
        self.total_data_collected = 0
        self.total_energy_consumed = 0
        self.total_flying_distance = 0
        self.hovering_time = 0
        self.charging_count = 0
        self.charging_time = 0  # 总充电时间(秒) - 论文公式19需要

    def reset(self):
        """Reset UAV state for new episode."""
        self.position = self.initial_position
        self.height = self.initial_height
        self.trajectory = [(self.initial_position, self.initial_height)]
        self.total_data_collected = 0
        self.total_energy_consumed = 0
        self.total_flying_distance = 0
        self.hovering_time = 0
        self.charging_count = 0
        self.charging_time = 0  # 重置充电时间
        if self.battery_capacity is not None:
            self.current_energy = self.battery_capacity
        else:
            self.current_energy = float('inf')

    def start_mission(self):
        """
        Clear cumulative mission metrics while keeping the current pose.

        This is useful when the UAV first performs the paper's detection cruise and
        then starts the actual data-collection mission from the chosen initial spot.
        """
        self.trajectory = [(self.position, self.height)]
        self.total_data_collected = 0
        self.total_energy_consumed = 0
        self.total_flying_distance = 0
        self.hovering_time = 0
        self.charging_count = 0
        self.charging_time = 0

    def move_to(self, new_position, new_height):
        """
        Move UAV to a new position and height.

        Args:
            new_position: (x, y) target position
            new_height: Target height in meters

        Returns:
            Energy consumed for flying
        """
        # Calculate 3D distance
        dx = new_position[0] - self.position[0]
        dy = new_position[1] - self.position[1]
        dz = new_height - self.height
        distance = np.sqrt(dx**2 + dy**2 + dz**2)

        # Calculate flying energy: E_f = P_v * distance
        flying_energy = self.flying_power * distance

        # Check battery (skip if unlimited)
        if self.battery_capacity is not None and self.current_energy < flying_energy:
            raise ValueError(
                f"Insufficient energy to fly: need {flying_energy:.0f} J, "
                f"have {self.current_energy:.0f} J"
            )

        # Update state
        self.position = new_position
        self.height = new_height
        self.total_energy_consumed += flying_energy
        self.total_flying_distance += distance
        self.current_energy -= flying_energy
        self.trajectory.append((new_position, new_height))

        return flying_energy

    def hover_and_serve(self, service_time):
        """
        Hover at current position to serve sensors.

        Args:
            service_time: Hovering time in seconds

        Returns:
            Energy consumed for hovering
        """
        hovering_energy = self.hovering_power * service_time
        if self.battery_capacity is not None and self.current_energy < hovering_energy:
            raise ValueError(
                f"Insufficient energy to hover: need {hovering_energy:.0f} J, "
                f"have {self.current_energy:.0f} J"
            )
        self.total_energy_consumed += hovering_energy
        self.hovering_time += service_time
        self.current_energy -= hovering_energy
        return hovering_energy

    def charge(self, charging_energy, charging_time):
        """
        Charge the UAV at a wireless charging spot.

        Args:
            charging_energy: Energy obtained from charging in Joules
            charging_time: Time spent charging in seconds

        Returns:
            Energy added
        """
        self.charging_time += charging_time  # 记录充电时间
        self.charging_count += 1
        if self.battery_capacity is not None:
            energy_added = min(charging_energy, self.battery_capacity - self.current_energy)
            self.current_energy = min(self.battery_capacity, self.current_energy + charging_energy)
            return energy_added
        return charging_energy

    def needs_charging(self, estimated_energy_needed=0):
        """
        Check if UAV needs charging to perform an operation.

        Args:
            estimated_energy_needed: Estimated energy required in Joules

        Returns:
            True if UAV needs charging
        """
        if self.battery_capacity is None:
            return False
        return self.current_energy < estimated_energy_needed

    def collect_data(self, data_amount):
        """
        Record collected data.

        Args:
            data_amount: Amount of data collected in bits
        """
        self.total_data_collected += data_amount

    def get_state(self):
        """
        Get current UAV state.

        Returns:
            Dictionary with UAV state
        """
        return {
            'position': self.position,
            'height': self.height,
            'data_collected': self.total_data_collected,
            'energy_consumed': self.total_energy_consumed,
            'flying_distance': self.total_flying_distance,
            'hovering_time': self.hovering_time,
            'charging_count': self.charging_count,
            'charging_time': self.charging_time
        }

    def __repr__(self):
        return (f"UAV(pos={self.position}, height={self.height}m, "
                f"data={self.total_data_collected:.0f}bits)")
