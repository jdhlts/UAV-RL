"""
Channel model for UAV data collection.
Implements path loss, fading, and throughput calculation.
"""

import numpy as np


class ChannelModel:
    """
    Wireless channel model for UAV-to-sensor communication.
    
    Implements:
    - Path loss model: L = 92.44 + 20*log10(d_km) + 20*log10(f_ghz) dB
    - Fast fading: Complex Gaussian
    - Shadowing: Log-normal distribution
    """
    
    def __init__(self, config, rng=None):
        """
        Initialize channel model.
        
        Args:
            config: Configuration object
            rng: Optional numpy random generator for deterministic sampling
        """
        self.config = config
        self.freq_ghz = config.F_GHZ
        self.bandwidth = config.B
        self.noise_watt = config.NOISE_WATT
        self.shadowing_std = getattr(config, 'SHADOWING_STD', 5)  # dB
        self.snr_threshold_db = getattr(
            config,
            'GAMMA_0_DB',
            10 * np.log10(getattr(config, 'GAMMA_0_LINEAR', 10))
        )
        self.alpha_min_rad = getattr(config, 'ALPHA_MIN_RAD', np.radians(30))
        self.rng = rng
        
    def calculate_distance(self, pos1, pos2, height1=0, height2=0):
        """
        Calculate 3D Euclidean distance.
        
        Args:
            pos1: (x, y) of first point
            pos2: (x, y) of second point
            height1: Height of first point
            height2: Height of second point
        
        Returns:
            3D distance in meters
        """
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        dz = height1 - height2
        return np.sqrt(dx**2 + dy**2 + dz**2)
    
    def calculate_path_loss_db(self, distance_m):
        """
        Calculate path loss in dB.
        L = 92.44 + 20*log10(d_km) + 20*log10(f_ghz)
        
        Args:
            distance_m: Distance in meters
        
        Returns:
            Path loss in dB
        """
        if distance_m <= 0:
            return 0
        distance_km = distance_m / 1000
        return 92.44 + 20 * np.log10(distance_km) + 20 * np.log10(self.freq_ghz)
    
    def calculate_fading(self):
        """
        Generate fast fading coefficient (complex Gaussian).
        
        Returns:
            Complex fading coefficient
        """
        # Complex Gaussian CN(0, 1)
        if self.rng is None:
            real_part = np.random.randn()
            imag_part = np.random.randn()
        else:
            real_part = self.rng.normal()
            imag_part = self.rng.normal()
        return (real_part + 1j * imag_part) / np.sqrt(2)
    
    def calculate_shadowing(self):
        """
        Generate shadowing (log-normal distribution).
        
        Returns:
        Shadowing in dB
        """
        if self.rng is None:
            return np.random.randn() * self.shadowing_std
        return self.rng.normal() * self.shadowing_std
    
    def calculate_channel_gain(self, sensor, uav_position, uav_height):
        """
        Calculate channel gain including path loss and fading.
        
        Args:
            sensor: Sensor object
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
        
        Returns:
            Channel gain (linear scale)
        """
        # Calculate distance
        distance = self.calculate_distance(
            sensor.position, 
            uav_position, 
            height1=0,  # Sensor at ground
            height2=uav_height
        )
        
        # Path loss
        path_loss_db = self.calculate_path_loss_db(distance)
        
        # Fast fading is part of the channel gain. A larger fading amplitude
        # should increase |h|^2 rather than increase the propagation loss.
        fading = self.calculate_fading()
        fading_power = np.abs(fading) ** 2

        # Treat positive shadowing samples as additional loss in dB, matching
        # the path-loss-with-shadowing convention used in the paper.
        shadowing_db = self.calculate_shadowing()

        path_gain = 10 ** (-path_loss_db / 10)
        shadowing_gain = 10 ** (-shadowing_db / 10)
        channel_gain = path_gain * fading_power * shadowing_gain
        
        return channel_gain

    def evaluate_link(self, sensor, uav_position, uav_height):
        """
        Evaluate a single instantaneous link realization.

        The paper's throughput expression in Eq. (1) is conditional on the
        same instantaneous channel realization: the throughput is nonzero only
        when both the elevation-angle constraint and the SNR threshold are met.

        Returns:
            Dictionary with SNR/constraint flags and the resulting throughput.
        """
        channel_gain = self.calculate_channel_gain(sensor, uav_position, uav_height)
        signal_power = sensor.tx_power * channel_gain
        snr_linear = signal_power / self.noise_watt
        snr_db = 10 * np.log10(snr_linear + 1e-10)
        elevation_ok = sensor.check_elevation_constraint(
            uav_position,
            uav_height,
            self.alpha_min_rad,
        )
        snr_ok = sensor.check_snr_constraint(snr_db, self.snr_threshold_db)
        throughput = self.bandwidth * np.log2(1 + snr_linear) if (snr_ok and elevation_ok) else 0.0

        return {
            'channel_gain': channel_gain,
            'snr_linear': snr_linear,
            'snr_db': snr_db,
            'snr_ok': snr_ok,
            'elevation_ok': elevation_ok,
            'throughput': throughput,
        }
    
    def calculate_snr(self, sensor, uav_position, uav_height):
        """
        Calculate Signal-to-Noise Ratio (SNR).
        
        Args:
            sensor: Sensor object
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
        
        Returns:
            SNR in dB
        """
        channel_gain = self.calculate_channel_gain(sensor, uav_position, uav_height)
        signal_power = sensor.tx_power * channel_gain
        snr_linear = signal_power / self.noise_watt
        snr_db = 10 * np.log10(snr_linear + 1e-10)
        return snr_db
    
    def calculate_throughput(self, sensor, uav_position, uav_height):
        """
        Calculate data throughput according to Eq. (1) in the paper.

        The paper defines the instantaneous throughput as Shannon capacity
        only when both the elevation-angle constraint and the SNR threshold are
        satisfied. Otherwise the UAV cannot serve the sensor and the
        throughput is 0.
        
        Args:
            sensor: Sensor object
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
        
        Returns:
            Throughput in bits per second
        """
        return self.evaluate_link(sensor, uav_position, uav_height)['throughput']
    
    def check_constraints(self, sensor, uav_position, uav_height):
        """
        Check if SNR and elevation angle constraints are satisfied.
        
        Args:
            sensor: Sensor object
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
        
        Returns:
            (snr_ok, elevation_ok): Tuple of boolean values
        """
        metrics = self.evaluate_link(sensor, uav_position, uav_height)
        snr_ok = metrics['snr_ok']
        elevation_ok = metrics['elevation_ok']
        return snr_ok, elevation_ok
    
    def get_available_sensors(self, grid, uav_position, uav_height):
        """
        Get list of sensors in a grid that satisfy communication constraints.
        
        Args:
            grid: Grid object
            uav_position: (x, y) of UAV
            uav_height: Height of UAV in meters
        
        Returns:
            List of available sensors with their throughputs
        """
        available = []
        for sensor in grid.sensors:
            if sensor.cached_data <= 0:
                continue
            metrics = self.evaluate_link(sensor, uav_position, uav_height)
            if metrics['snr_ok'] and metrics['elevation_ok']:
                available.append({
                    'sensor': sensor,
                    'throughput': metrics['throughput'],
                    'snr_db': metrics['snr_db'],
                })
        return available
