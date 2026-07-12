"""
Configuration file for the paper-faithful UAV data collection simulation.

The defaults in this file follow Table I of:
"Energy-Efficient UAV-Enabled Data Collection via Wireless Charging:
 A Reinforcement Learning Approach"
"""

import numpy as np
from types import SimpleNamespace

# ==============================================================================
# System Parameters
# ==============================================================================

# Hexagonal cell (honeycomb) settings
N = 7  # Number of grids in the paper (center cell + 6 neighbors)
HEX_RADIUS = 500  # Cell radius L_0 in meters
HEX_APOTHEM = HEX_RADIUS * np.cos(np.pi / 6)  # Apothem (distance from center to edge midpoint) = R * cos(30°)
HEX_WIDTH = 2 * HEX_APOTHEM  # Width of hexagon (flat-to-flat) = R * √3
NUM_SENSORS_PER_GRID = 4  # J: Number of sensors per grid

# Hovering heights: F = [1, 2, ..., n_H] * zeta
N_H = 2  # Number of hovering heights
ZETA = 10  # Minimal height step in meters
HOVERING_HEIGHTS = [(i + 1) * ZETA for i in range(N_H)]  # [10, 20] m

# Sensor data
Z = 2e6  # Default/Table-I data amount per sensor in bits
FIG4_Z = 5e3  # Fig. 4 explicitly uses Z = 5 x 10^3 bits

# ==============================================================================
# Communication Parameters
# ==============================================================================

B = 50e6  # Bandwidth in Hz
P_0 = 2e-3  # Transmission power in Watts
NOISE_PSD_DBM_PER_HZ = -174  # Gaussian white noise PSD
NOISE_PSD_WATT_PER_HZ = 10 ** ((NOISE_PSD_DBM_PER_HZ - 30) / 10)
NOISE_WATT = NOISE_PSD_WATT_PER_HZ * B
GAMMA_0_LINEAR = 100  # SNR threshold used in the paper
GAMMA_0_DB = 10 * np.log10(GAMMA_0_LINEAR)
# The paper does not provide an explicit numeric alpha_min in Table I.
# Using the geometry implied by the minimal height beta=zeta and cell radius L0
# keeps the default detection region consistent with the published figures.
ALPHA_MIN = np.degrees(np.arctan(ZETA / HEX_RADIUS))
ALPHA_MIN_RAD = np.radians(ALPHA_MIN)  # Radians

# Frequency
F_GHZ = 2  # Frequency in GHz
F_HZ = F_GHZ * 1e9  # Frequency in Hz

# ==============================================================================
# UAV Energy Parameters
# ==============================================================================

P_V = 2e-8  # Flying power per unit distance in W/(m/s)
P_S = 2e-10  # Hovering power in Watts
TAU_0 = 1e-3  # Service time slot in seconds
TAU_W = 10  # Wireless charging time in seconds
E_W = 1e-6  # Energy obtained per charging in Joules
V = 20  # UAV flying speed in m/s

BATTERY_CAPACITY = None  # The paper models charging delay analytically, not battery state explicitly

# ==============================================================================
# Q-learning Parameters
# ==============================================================================

PSI = 1.0  # Learning rate
DELTA = 0.5  # Discount factor
XI = 0.5  # Exploration/exploitation tradeoff
CONVERGENCE_THRESHOLD = 1.0  # Small positive threshold in Algorithm 1/2

# ==============================================================================
# Channel Model Parameters
# ==============================================================================

# Path loss model: L = 92.44 + 20*log10(L_km) + 20*log10(f_GHz) dB
# Fast fading: Complex Gaussian CN(0, 1)
# Shadowing: Log-normal distribution with 5 dB standard deviation
SHADOWING_STD = 5  # dB

# ==============================================================================
# Simulation Parameters
# ==============================================================================

RANDOM_SEED = 42
MAX_EPISODES = 100
MAX_STEPS_PER_EPISODE = 10000

# ==============================================================================
# Derived Parameters
# ==============================================================================

def get_hex_grid_centers(n_cells=N, radius=HEX_RADIUS):
    """
    Generate center coordinates for hexagonal honeycomb layout.
    
    Layout pattern (for 19 cells, 3 layers):
          0   1   2   3   4
        0   1   2   3   4   5
          0   1   2   3   4
        0   1   2   3   4   5
          0   1   2   3   4
        0   1   2   3   4   5
          0   1   2   3   4
    
    Args:
        n_cells: Number of hexagonal cells
        radius: Hexagon circumradius (R)
    
    Returns:
        List of (x, y) coordinates for each cell center
    """
    centers = []
    
    # Hexagonal grid spacing
    # Horizontal spacing = R * √3 (distance between adjacent hex centers horizontally)
    # Vertical spacing = R * 1.5 (distance between adjacent rows)
    dx = radius * np.sqrt(3)  # horizontal spacing
    dy = radius * 1.5  # vertical spacing
    
    # Center cell (layer 0)
    centers.append((0, 0))
    
    if n_cells > 1:
        # Layer 1: 6 cells surrounding center
        # Positions at angles: 0°, 60°, 120°, 180°, 240°, 300°
        for k in range(6):
            angle = k * np.pi / 3  # 0, 60, 120, 180, 240, 300 degrees
            x = 2 * radius * np.cos(angle + np.pi/6)  # offset by 30° for flat-topped hexagons
            y = 2 * radius * np.sin(angle + np.pi/6)
            centers.append((x, y))
    
    if n_cells > 7:
        # Layer 2: 12 cells
        # Two rings of cells at distance 2R from center
        for k in range(6):
            # Inner ring of layer 2 (at angles 30°, 90°, 150°, 210°, 270°, 330°)
            angle = k * np.pi / 3 + np.pi / 6
            x = 2 * dx * np.cos(angle)
            y = 2 * dx * np.sin(angle)
            centers.append((x, y))
        
        for k in range(6):
            # Outer ring of layer 2 (at angles 0°, 60°, 120°, 180°, 240°, 300°)
            angle = k * np.pi / 3
            x = 2 * radius * np.sqrt(3) * np.cos(angle)
            y = 2 * radius * np.sqrt(3) * np.sin(angle) - radius  # Adjust for honeycomb
            # Actually, let's use a simpler approach for layer 2
            # These are cells at "distance 2" in hex grid coordinates
            
        # Clear and use a cleaner hex grid coordinate approach
        centers = [(0, 0)]  # Reset with center
        
        # Use axial coordinates for hex grid (q, r)
        # Convert axial to cartesian: x = R * √3 * (q + r/2), y = R * 3/2 * r
        axial_coords = [(0, 0)]  # Center
        
        # Layer 1: distance 1
        axial_coords.extend([
            (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)
        ])
        
        # Layer 2: distance 2
        if n_cells > 7:
            axial_coords.extend([
                (2, 0), (2, -1), (2, -2), (1, -2), (0, -2),
                (-1, -1), (-2, 0), (-2, 1), (-2, 2), (-1, 2),
                (0, 2), (1, 1)
            ])
        
        # Convert axial to cartesian for flat-topped hexagons
        centers = []
        for q, r in axial_coords[:n_cells]:
            x = radius * np.sqrt(3) * (q + r / 2)
            y = radius * 1.5 * r
            centers.append((x, y))
    
    return centers


def get_grid_center(grid_id, n_grids_per_side=None):
    """
    Get the center coordinates of a hexagonal grid cell.
    
    Args:
        grid_id: Grid ID (0 to N-1)
        n_grids_per_side: Not used for hexagonal layout (kept for compatibility)
    
    Returns:
        (x, y) coordinates of grid center
    """
    centers = get_hex_grid_centers(N, HEX_RADIUS)
    if 0 <= grid_id < len(centers):
        return centers[grid_id]
    else:
        raise ValueError(f"Invalid grid_id {grid_id}. Must be between 0 and {len(centers)-1}")


def get_hex_neighbors(grid_id):
    """
    Get the neighbor cell IDs for a given hexagonal cell.
    
    Args:
        grid_id: Grid ID
    
    Returns:
        List of neighbor grid IDs
    """
    # Define neighbor relationships based on axial coordinates
    # For flat-topped hexagons with axial coords (q, r), neighbors are:
    # (q+1, r), (q+1, r-1), (q, r-1), (q-1, r), (q-1, r+1), (q, r+1)
    
    axial_coords = [
        (0, 0),  # 0: center
        (1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1),  # 1-6: layer 1
        (2, 0), (2, -1), (2, -2), (1, -2), (0, -2), (-1, -1),  # 7-12: layer 2 part
        (-2, 0), (-2, 1), (-2, 2), (-1, 2), (0, 2), (1, 1)   # 13-18: layer 2 part
    ]
    
    if grid_id >= len(axial_coords):
        return []
    
    q, r = axial_coords[grid_id]
    neighbors_axial = [
        (q + 1, r), (q + 1, r - 1), (q, r - 1),
        (q - 1, r), (q - 1, r + 1), (q, r + 1)
    ]
    
    neighbor_ids = []
    for nq, nr in neighbors_axial:
        if (nq, nr) in axial_coords:
            neighbor_ids.append(axial_coords.index((nq, nr)))
    
    return neighbor_ids


def point_in_hexagon(point, center, radius):
    """
    Check if a point is inside a regular hexagon.
    
    Args:
        point: (x, y) coordinates of the point
        center: (x, y) coordinates of hexagon center
        radius: Hexagon circumradius (R)
    
    Returns:
        True if point is inside hexagon, False otherwise
    """
    x, y = point
    cx, cy = center
    
    # Transform to hexagon-local coordinates
    dx = abs(x - cx)
    dy = abs(y - cy)
    
    # For a flat-topped hexagon:
    # The hexagon can be defined by the intersection of 3 pairs of parallel lines
    # Check if point is within the hexagon bounds
    apothem = radius * np.cos(np.pi / 6)  # R * cos(30°)
    
    # Horizontal bounds
    if dx > 2 * apothem:
        return False
    
    # Diagonal bounds (30° and 150° lines)
    # The hexagon extends radius in x at y=0, and 0.5*radius in x at y=±apothem
    if dy > radius + radius * 0.5:
        return False
    
    # Check the slanted edges: |x| <= apothem + (R/2 - |y|/√3)
    # Actually, simpler check using the fact that hexagon is intersection of 3 strips
    # Horizontal strip: |y| <= R * √3 / 2 = apothem
    # Two diagonal strips rotated ±60°
    
    # More precise check for flat-topped hexagon
    # Distance to the 6 edges
    if dy > apothem:
        return False
    
    # Check diagonal constraints
    # Line at 60°: x * √3/2 + y * 1/2 = R  =>  √3*x + y = 2R
    if np.sqrt(3) * dx + dy > 2 * radius:
        return False
    
    return True


def get_hex_bound(center, radius):
    """
    Get the bounding box of a hexagon.
    
    Args:
        center: (x, y) coordinates of hexagon center
        radius: Hexagon circumradius (R)
    
    Returns:
        (x_min, x_max, y_min, y_max) bounding box
    """
    cx, cy = center
    apothem = radius * np.cos(np.pi / 6)
    return (cx - apothem, cx + apothem, cy - radius, cy + radius)


def calculate_distance_3d(pos1, pos2, height1=0, height2=0):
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


def calculate_path_loss(distance_km, freq_ghz):
    """
    Calculate path loss using the model from the paper.
    L = 92.44 + 20*log10(L_km) + 20*log10(f_GHz) dB
    
    Args:
        distance_km: Distance in kilometers
        freq_ghz: Frequency in GHz
    
    Returns:
        Path loss in dB
    """
    if distance_km <= 0:
        return 0
    return 92.44 + 20 * np.log10(distance_km) + 20 * np.log10(freq_ghz)


def build_config(seed=None):
    """
    Build a runtime config object from the defaults in this module.

    Args:
        seed: Optional random seed override.

    Returns:
        SimpleNamespace with the parameters expected by the simulation code.
    """
    runtime_seed = RANDOM_SEED if seed is None else seed
    return SimpleNamespace(
        # Topology
        N=N,
        N_H=N_H,
        NUM_SENSORS_PER_GRID=NUM_SENSORS_PER_GRID,
        HEX_RADIUS=HEX_RADIUS,
        HEX_APOTHEM=HEX_APOTHEM,
        HEX_WIDTH=HEX_WIDTH,
        HOVERING_HEIGHTS=list(HOVERING_HEIGHTS),
        Z=Z,
        FIG4_Z=FIG4_Z,
        # Communication
        B=B,
        P_0=P_0,
        NOISE_PSD_DBM_PER_HZ=NOISE_PSD_DBM_PER_HZ,
        NOISE_PSD_WATT_PER_HZ=NOISE_PSD_WATT_PER_HZ,
        NOISE_WATT=NOISE_WATT,
        GAMMA_0_LINEAR=GAMMA_0_LINEAR,
        GAMMA_0_DB=GAMMA_0_DB,
        ALPHA_MIN=ALPHA_MIN,
        ALPHA_MIN_RAD=ALPHA_MIN_RAD,
        F_GHZ=F_GHZ,
        F_HZ=F_HZ,
        SHADOWING_STD=SHADOWING_STD,
        # Energy and timing
        P_V=P_V,
        P_S=P_S,
        TAU_0=TAU_0,
        TAU_W=TAU_W,
        E_W=E_W,
        V=V,
        BATTERY_CAPACITY=BATTERY_CAPACITY,
        # Learning
        PSI=PSI,
        DELTA=DELTA,
        XI=XI,
        CONVERGENCE_THRESHOLD=CONVERGENCE_THRESHOLD,
        # Simulation
        RANDOM_SEED=runtime_seed,
        MAX_EPISODES=MAX_EPISODES,
        MAX_STEPS_PER_EPISODE=MAX_STEPS_PER_EPISODE,
        COUNT_CRUISE_IN_METRICS=False,
        RANDOM_INITIAL_STATE=True,
        RANDOM_INITIAL_ACTION=True,
        INITIAL_GRID_ID=0,
        INITIAL_HEIGHT_IDX=0,
        USE_FIXED_SERVICE_THROUGHPUT=False,
        PAPER_ONLINE_MISSION_MODE=True,
        SENSOR_DEPLOYMENT_STYLE='nested_radial',
        MAX_SENSOR_CANDIDATES=10,
        NESTED_RADIAL_EXPONENT=0.8,
        NESTED_RADIAL_JITTER=0.02,
        # Helpers
        get_grid_center=get_grid_center,
        get_hex_neighbors=get_hex_neighbors,
        calculate_distance_3d=calculate_distance_3d,
        calculate_path_loss=calculate_path_loss,
    )
