"""
Basic unit tests for UAV Data Collection system.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import config as cfg
from src.models.sensor import Sensor
from src.models.grid import Grid
from src.models.uav import UAV
from src.models.environment import Environment
from src.channel.channel_model import ChannelModel
from src.energy.energy_model import EnergyModel


def test_sensor():
    """Test Sensor class."""
    print("Testing Sensor...")
    sensor = Sensor(
        sensor_id="S1",
        position=(50, 50),
        grid_id=0,
        data_amount=5000,
        tx_power=0.1
    )

    assert sensor.id == "S1"
    assert sensor.position == (50, 50)
    assert sensor.cached_data == 5000

    # Test elevation angle
    angle = sensor.get_elevation_angle((50, 50), 10)
    assert angle == np.pi / 2  # Directly above

    # Test data collection
    collected = sensor.collect_data()
    assert collected == 5000
    assert sensor.cached_data == 0

    print("  Sensor tests passed!")


def test_grid():
    """Test Grid class."""
    print("Testing Grid...")
    grid = Grid(
        grid_id=0,
        center=(50, 50),
        radius=100,
        num_sensors=5,
        data_amount=5000,
        tx_power=0.1,
        random_seed=42
    )

    assert grid.id == 0
    assert grid.center == (50, 50)
    assert len(grid.sensors) == 5
    assert grid.has_charger == True

    print("  Grid tests passed!")


def test_uav():
    """Test UAV class."""
    print("Testing UAV...")
    uav = UAV(
        initial_position=(0, 0),
        initial_height=10,
        velocity=10,
        flying_power=100,
        hovering_power=500
    )

    assert uav.position == (0, 0)
    assert uav.height == 10

    # Test movement
    energy_consumed = uav.move_to((100, 0), 20)
    assert uav.position == (100, 0)
    assert uav.height == 20
    assert energy_consumed > 0

    # Test hovering
    hover_energy = uav.hover_and_serve(1)
    assert hover_energy == 500  # P_S * time

    print("  UAV tests passed!")


def test_energy_model():
    """Test paper-aligned energy and delay formulas."""
    print("Testing EnergyModel...")

    class MockConfig:
        P_V = 100
        P_S = 500
        V = 10
        TAU_0 = 1
        TAU_W = 60
        E_W = 1000

    model = EnergyModel(MockConfig())

    assert model.calculate_flying_energy(100) == 10000
    assert model.calculate_hovering_energy(2) == 1000
    assert model.calculate_total_delay(100, hovering_time=5, charging_count=2) == 130

    print("  EnergyModel tests passed!")


def test_channel_model():
    """Test ChannelModel class."""
    print("Testing ChannelModel...")

    class MockConfig:
        F_GHZ = 2
        B = 1e6
        NOISE_WATT = 1e-13

    config = MockConfig()
    channel = ChannelModel(config)

    # Test path loss
    loss = channel.calculate_path_loss_db(1000)  # 1 km
    assert loss > 0

    # Test distance
    dist = channel.calculate_distance((0, 0), (100, 0), 0, 10)
    assert np.isclose(dist, np.sqrt(100**2 + 10**2))

    class DeterministicChannel(ChannelModel):
        def __init__(self, config, fading):
            super().__init__(config)
            self.fading = fading

        def calculate_fading(self):
            return self.fading

        def calculate_shadowing(self):
            return 0

    sensor = Sensor(
        sensor_id="S1",
        position=(0, 0),
        grid_id=0,
        data_amount=5000,
        tx_power=0.1,
    )
    weak_gain = DeterministicChannel(config, 0.5 + 0j).calculate_channel_gain(sensor, (100, 0), 10)
    strong_gain = DeterministicChannel(config, 2.0 + 0j).calculate_channel_gain(sensor, (100, 0), 10)
    assert strong_gain > weak_gain

    print("  ChannelModel tests passed!")


def test_environment():
    """Test Environment class."""
    print("Testing Environment...")

    class MockConfig:
        N = 4
        N_H = 2
        NUM_SENSORS_PER_GRID = 3
        HEX_RADIUS = 100
        HEX_APOTHEM = 100 * np.cos(np.pi / 6)
        HOVERING_HEIGHTS = [10, 20]
        Z = 5000
        P_0 = 0.1
        V = 10
        P_V = 100
        P_S = 500
        TAU_0 = 1
        TAU_W = 60
        E_W = 1000
        PSI = 1.0
        DELTA = 0.9
        XI = 0.7
        CONVERGENCE_THRESHOLD = 10
        MAX_STEPS_PER_EPISODE = 1000
        RANDOM_SEED = 42
        GAMMA_0 = 10
        F_GHZ = 2
        F_HZ = 2e9
        B = 1e6
        NOISE_WATT = 1e-13
        ALPHA_MIN = 30
        ALPHA_MIN_RAD = np.radians(30)

        @staticmethod
        def get_grid_center(grid_id, n_grids_per_side=None):
            # Simple grid layout for testing
            row = grid_id // 2
            col = grid_id % 2
            x = col * 100 + 50
            y = row * 100 + 50
            return (x, y)

    config = MockConfig()
    env = Environment(config)

    assert env.n_grids == 4
    assert len(env.grids) == 4
    assert len(env.all_sensors) == 12  # 4 grids * 3 sensors

    # Test reset
    state = env.reset()
    assert len(state) == 3  # (grid_id, height_idx, height)

    # Test uav_cruise
    detected = env.uav_cruise()
    assert len(detected) == 8  # 4 grids * 2 heights

    print("  Environment tests passed!")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Running Unit Tests")
    print("=" * 60)

    test_sensor()
    test_grid()
    test_uav()
    test_energy_model()
    test_channel_model()
    test_environment()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == '__main__':
    run_all_tests()
