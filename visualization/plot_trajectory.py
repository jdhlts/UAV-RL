"""
UAV trajectory visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib.patches as mpatches


def get_hexagon_vertices(center, radius):
    """Get vertices of a flat-topped hexagon."""
    angles = np.linspace(0, 2*np.pi, 7)[:-1]  # 6 vertices
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)
    return np.column_stack([x, y])


def plot_uav_trajectory(env, algorithm_name="QEDU", save_path=None):
    """
    Plot UAV trajectory and sensor distribution for hexagonal grid.
    
    Args:
        env: Environment object
        algorithm_name: Name of the algorithm
        save_path: Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Get hexagon parameters
    hex_radius = env.hex_radius
    
    # Draw hexagonal grid cells
    for grid in env.grids:
        center = grid.center
        
        # Hexagon vertices
        hex_patch = Polygon(
            get_hexagon_vertices(center, hex_radius),
            linewidth=1.5, edgecolor='gray', facecolor='none', alpha=0.6
        )
        ax.add_patch(hex_patch)
        
        # Grid ID at center
        ax.text(center[0], center[1], f'G{grid.id}',
                ha='center', va='center', fontsize=9, color='gray', fontweight='bold')
    
    # Plot sensors
    for sensor in env.all_sensors:
        color = 'green' if sensor.is_served else 'red'
        marker = 'o' if sensor.is_served else 'x'
        ax.plot(sensor.position[0], sensor.position[1], 
                marker=marker, color=color, markersize=5, alpha=0.7)
    
    # Plot UAV trajectory
    trajectory = env.uav.trajectory
    if len(trajectory) > 1:
        x_coords = [pos[0][0] for pos in trajectory]
        y_coords = [pos[0][1] for pos in trajectory]
        heights = [pos[1] for pos in trajectory]
        
        # Plot trajectory with color indicating height
        scatter = ax.scatter(x_coords, y_coords, c=heights, cmap='viridis',
                           s=50, edgecolors='blue', linewidths=1, zorder=5)
        ax.plot(x_coords, y_coords, 'b-', alpha=0.5, linewidth=1, zorder=4)
        
        # Mark start and end points
        ax.plot(x_coords[0], y_coords[0], 'go', markersize=12, 
                label='Start', zorder=6)
        ax.plot(x_coords[-1], y_coords[-1], 'r*', markersize=15, 
                label='End', zorder=6)
        
        # Add colorbar for height
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Hovering Height (m)')
    
    # Plot wireless chargers
    for grid in env.grids:
        if grid.has_charger:
            ax.plot(grid.charger_position[0], grid.charger_position[1],
                   's', color='orange', markersize=10, markeredgecolor='black',
                   markeredgewidth=1, label='Charger' if grid.id == 0 else "")
    
    # Legend
    served_patch = mpatches.Patch(color='green', label='Served Sensor')
    unserved_patch = mpatches.Patch(color='red', label='Unserved Sensor')
    ax.legend(handles=[served_patch, unserved_patch], loc='upper right')
    
    # Labels and title
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title(f'UAV Trajectory - {algorithm_name}\n'
                f'Data: {env.uav.total_data_collected:.0f} bits, '
                f'Energy: {env.uav.total_energy_consumed:.0f} J, '
                f'Steps: {len(trajectory)}')
    
    # Set equal aspect ratio
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    # Set axis limits based on hexagonal layout
    all_centers = [grid.center for grid in env.grids]
    min_x = min(c[0] for c in all_centers)
    max_x = max(c[0] for c in all_centers)
    min_y = min(c[1] for c in all_centers)
    max_y = max(c[1] for c in all_centers)
    margin = hex_radius * 1.5
    ax.set_xlim(min_x - margin, max_x + margin)
    ax.set_ylim(min_y - margin, max_y + margin)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax


def plot_3d_trajectory(env, algorithm_name="QEDU", save_path=None):
    """
    Plot 3D UAV trajectory.
    
    Args:
        env: Environment object
        algorithm_name: Name of the algorithm
        save_path: Path to save the figure
    """
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot sensors
    for sensor in env.all_sensors:
        color = 'green' if sensor.is_served else 'red'
        ax.scatter(sensor.position[0], sensor.position[1], 0,
                  c=color, marker='o', s=20, alpha=0.5)
    
    # Plot UAV trajectory
    trajectory = env.uav.trajectory
    if len(trajectory) > 1:
        x_coords = [pos[0][0] for pos in trajectory]
        y_coords = [pos[0][1] for pos in trajectory]
        heights = [pos[1] for pos in trajectory]
        
        # Plot trajectory line
        ax.plot(x_coords, y_coords, heights, 'b-', linewidth=2, label='Trajectory')
        
        # Plot points with height coloring
        scatter = ax.scatter(x_coords, y_coords, heights, c=range(len(heights)),
                           cmap='plasma', s=30, zorder=5)
        
        # Mark start and end
        ax.scatter(x_coords[0], y_coords[0], heights[0], 
                  c='green', marker='o', s=100, label='Start')
        ax.scatter(x_coords[-1], y_coords[-1], heights[-1], 
                  c='red', marker='*', s=150, label='End')
        
        plt.colorbar(scatter, ax=ax, label='Time Step')
    
    # Labels
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_zlabel('Height (m)')
    ax.set_title(f'3D UAV Trajectory - {algorithm_name}')
    ax.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig, ax
