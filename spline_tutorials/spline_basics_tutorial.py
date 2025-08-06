#!/usr/bin/env python3
"""
B-Spline Tutorial 1: Basic Concepts and Why Smoothness Matters

This tutorial introduces the fundamental concepts of splines and demonstrates why smooth
trajectories are crucial for robotics and motion planning. We'll compare different curve
representations and show how splines solve real engineering problems.

Learning Objectives:
- Understand what splines are and why they exist
- See the difference between linear interpolation, polynomials, and splines
- Learn why smoothness matters in robotics (jerk, energy, actuator stress)
- Visualize the impact of different curve representations
- Connect mathematical concepts to real-world applications

Prerequisites: Basic Python and numpy, basic understanding of derivatives
Time: 30-45 minutes

Author: B-Spline Learning Series for OMG-Tools
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import warnings
warnings.filterwarnings('ignore')

def introduction_to_curves():
    """
    Introduction to different ways of representing curves.
    """
    print("=" * 80)
    print("B-SPLINE TUTORIAL 1: BASIC CONCEPTS")
    print("=" * 80)
    
    print("""
    Welcome to the world of splines! 🎯
    
    WHAT ARE SPLINES?
    Splines are piecewise polynomial curves that provide smooth connections between points.
    Think of them as mathematical tools that create the smoothest possible path through 
    a set of points or control points.
    
    WHY DO WE NEED SPLINES?
    In robotics and motion planning, we need trajectories that are:
    1. SMOOTH: No sudden changes in direction (continuous derivatives)
    2. EFFICIENT: Minimal energy and actuator stress
    3. SAFE: Bounded accelerations and jerks
    4. OPTIMAL: Can be easily optimized mathematically
    
    Let's explore different ways to connect points and see why splines win!
    """)

def demonstrate_curve_types():
    """
    Visual comparison of different curve types connecting the same points.
    """
    print("\n" + "=" * 60)
    print("COMPARING DIFFERENT CURVE REPRESENTATIONS")
    print("=" * 60)
    
    # Define waypoints for a typical robot path
    waypoints = np.array([
        [0, 0],      # Start
        [2, 1],      # Around obstacle
        [4, 3],      # High point
        [6, 2],      # Descent
        [8, 4],      # Final climb
        [10, 4]      # End
    ])
    
    print(f"Robot waypoints to connect: {len(waypoints)} points")
    print("Path goes around obstacles, up hills, and to final destination")
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Method 1: Linear interpolation (piecewise linear)
    def plot_linear_interpolation(ax):
        x_linear = waypoints[:, 0]
        y_linear = waypoints[:, 1]
        
        ax.plot(x_linear, y_linear, 'r-', linewidth=3, label='Linear segments')
        ax.plot(x_linear, y_linear, 'ko', markersize=8, label='Waypoints')
        ax.set_title('1. Linear Interpolation (Piecewise Linear)', fontsize=14, fontweight='bold')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add annotations about problems
        ax.annotate('Sharp corner!\n(Infinite acceleration)', 
                   xy=(2, 1), xytext=(1, 2.5),
                   arrowprops=dict(arrowstyle='->', color='red'),
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
    
    # Method 2: Polynomial interpolation
    def plot_polynomial_interpolation(ax):
        # Fit single polynomial through all points
        x_points = waypoints[:, 0]
        y_points = waypoints[:, 1]
        
        # Fit polynomial of degree n-1 (goes through all points exactly)
        coeffs = np.polyfit(x_points, y_points, len(x_points)-1)
        poly = np.poly1d(coeffs)
        
        # Evaluate on fine grid
        x_fine = np.linspace(0, 10, 200)
        y_poly = poly(x_fine)
        
        ax.plot(x_fine, y_poly, 'g-', linewidth=3, label='Single polynomial')
        ax.plot(x_points, y_points, 'ko', markersize=8, label='Waypoints')
        ax.set_title('2. Single Polynomial Interpolation', fontsize=14, fontweight='bold')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(-2, 8)  # Limit y-axis due to oscillations
        
        # Add annotations about problems
        ax.annotate('Wild oscillations!\n(Runge phenomenon)', 
                   xy=(5, 6), xytext=(3, 7),
                   arrowprops=dict(arrowstyle='->', color='red'),
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
    
    # Method 3: Cubic spline (what we want!)
    def plot_cubic_spline(ax):
        from scipy.interpolate import CubicSpline
        
        x_points = waypoints[:, 0]
        y_points = waypoints[:, 1]
        
        # Create cubic spline
        cs = CubicSpline(x_points, y_points, bc_type='natural')
        
        # Evaluate on fine grid
        x_fine = np.linspace(0, 10, 200)
        y_spline = cs(x_fine)
        
        ax.plot(x_fine, y_spline, 'b-', linewidth=3, label='Cubic spline')
        ax.plot(x_points, y_points, 'ko', markersize=8, label='Waypoints')
        ax.set_title('3. Cubic Spline (Smooth!)', fontsize=14, fontweight='bold')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add annotations about benefits
        ax.annotate('Smooth curves!\n(Continuous 2nd derivative)', 
                   xy=(4, 3), xytext=(6, 1),
                   arrowprops=dict(arrowstyle='->', color='green'),
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))
    
    # Method 4: B-spline with control points
    def plot_bspline_approximation(ax):
        # Simple B-spline approximation (we'll learn the details later)
        from scipy.interpolate import splprep, splev
        
        # Create B-spline representation
        tck, u = splprep([waypoints[:, 0], waypoints[:, 1]], s=0.5, k=3)
        
        # Evaluate B-spline
        u_fine = np.linspace(0, 1, 200)
        x_bspline, y_bspline = splev(u_fine, tck)
        
        ax.plot(x_bspline, y_bspline, 'm-', linewidth=3, label='B-spline')
        ax.plot(waypoints[:, 0], waypoints[:, 1], 'ko', markersize=8, label='Control points')
        ax.set_title('4. B-Spline (Most Flexible!)', fontsize=14, fontweight='bold')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add annotations about benefits
        ax.annotate('Local control!\n(Move one point, affect small region)', 
                   xy=(4, 3.2), xytext=(7, 1.5),
                   arrowprops=dict(arrowstyle='->', color='purple'),
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='plum', alpha=0.7))
    
    # Create all four plots
    plot_linear_interpolation(ax1)
    plot_polynomial_interpolation(ax2)
    plot_cubic_spline(ax3)
    plot_bspline_approximation(ax4)
    
    plt.tight_layout()
    plt.savefig('/home/kalyan/Projects/omg-tools/spline_tutorials/curve_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Comparison plot saved as 'curve_comparison.png'")
    print("""
    OBSERVATIONS:
    1. LINEAR: Fast to compute, but creates sharp corners (bad for robots!)
    2. POLYNOMIAL: Goes through all points, but oscillates wildly
    3. CUBIC SPLINE: Smooth and well-behaved, good for simple cases
    4. B-SPLINE: Most flexible, allows local control and approximation
    """)

def why_smoothness_matters_robotics():
    """
    Demonstrates why smooth trajectories are crucial for robotics applications.
    """
    print("\n" + "=" * 60)
    print("WHY SMOOTHNESS MATTERS IN ROBOTICS")
    print("=" * 60)
    
    print("""
    Let's see what happens when a robot follows different types of trajectories:
    
    PHYSICAL CONSEQUENCES OF NON-SMOOTH TRAJECTORIES:
    1. INFINITE ACCELERATION: Sharp corners require infinite acceleration
    2. ACTUATOR STRESS: Motors and servos wear out from sudden changes
    3. ENERGY WASTE: Inefficient motion consumes more power
    4. VIBRATIONS: Sudden changes cause mechanical vibrations
    5. TRACKING ERRORS: Real systems can't follow discontinuous commands perfectly
    """)
    
    # Create time-based trajectories showing derivatives
    t = np.linspace(0, 5, 1000)
    
    # Linear trajectory with sharp turn at t=2.5
    def linear_trajectory(t):
        return np.where(t < 2.5, t, 5 - t)
    
    # Smooth spline trajectory
    def smooth_trajectory(t):
        # Smooth S-curve using tanh
        return 2.5 + 1.5 * np.tanh(2 * (t - 2.5))
    
    # Calculate derivatives numerically
    def calculate_derivatives(trajectory, t):
        dt = t[1] - t[0]
        pos = trajectory(t)
        vel = np.gradient(pos, dt)
        acc = np.gradient(vel, dt)
        jerk = np.gradient(acc, dt)
        return pos, vel, acc, jerk
    
    # Calculate for both trajectories
    pos_linear, vel_linear, acc_linear, jerk_linear = calculate_derivatives(linear_trajectory, t)
    pos_smooth, vel_smooth, acc_smooth, jerk_smooth = calculate_derivatives(smooth_trajectory, t)
    
    # Create comparison plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Position
    ax1.plot(t, pos_linear, 'r-', linewidth=3, label='Sharp corner trajectory')
    ax1.plot(t, pos_smooth, 'b-', linewidth=3, label='Smooth spline trajectory')
    ax1.set_title('Position vs Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Position (m)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Velocity
    ax2.plot(t, vel_linear, 'r-', linewidth=3, label='Sharp corner')
    ax2.plot(t, vel_smooth, 'b-', linewidth=3, label='Smooth spline')
    ax2.set_title('Velocity vs Time', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.annotate('Discontinuous!\n(Impossible for real systems)', 
                xy=(2.5, 0), xytext=(3.5, 0.5),
                arrowprops=dict(arrowstyle='->', color='red'),
                bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
    
    # Acceleration
    ax3.plot(t, acc_linear, 'r-', linewidth=3, label='Sharp corner')
    ax3.plot(t, acc_smooth, 'b-', linewidth=3, label='Smooth spline')
    ax3.set_title('Acceleration vs Time', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Acceleration (m/s²)')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_ylim(-10, 10)  # Limit for visibility
    ax3.annotate('Infinite spikes!\n(Would break motors)', 
                xy=(2.5, 5), xytext=(4, 7),
                arrowprops=dict(arrowstyle='->', color='red'),
                bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
    
    # Jerk (3rd derivative)
    ax4.plot(t, jerk_linear, 'r-', linewidth=3, label='Sharp corner')
    ax4.plot(t, jerk_smooth, 'b-', linewidth=3, label='Smooth spline')
    ax4.set_title('Jerk vs Time', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Jerk (m/s³)')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    ax4.set_ylim(-50, 50)  # Limit for visibility
    
    plt.tight_layout()
    plt.savefig('/home/kalyan/Projects/omg-tools/spline_tutorials/smoothness_importance.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Smoothness comparison saved as 'smoothness_importance.png'")
    
    # Print quantitative comparison
    print(f"\nQUANTITATIVE COMPARISON:")
    print(f"Sharp corner trajectory:")
    print(f"  - Max velocity: {np.max(np.abs(vel_linear)):.1f} m/s")
    print(f"  - Max acceleration: {np.max(np.abs(acc_linear)):.1f} m/s² (theoretical: ∞)")
    print(f"  - Max jerk: {np.max(np.abs(jerk_linear)):.1f} m/s³ (theoretical: ∞)")
    
    print(f"\nSmooth spline trajectory:")
    print(f"  - Max velocity: {np.max(np.abs(vel_smooth)):.1f} m/s")
    print(f"  - Max acceleration: {np.max(np.abs(acc_smooth)):.1f} m/s²")
    print(f"  - Max jerk: {np.max(np.abs(jerk_smooth)):.1f} m/s³")

def energy_analysis():
    """
    Shows how smooth trajectories save energy and reduce wear.
    """
    print("\n" + "=" * 60)
    print("ENERGY AND EFFICIENCY ANALYSIS")
    print("=" * 60)
    
    print("""
    ENERGY CONSIDERATIONS:
    - Smooth trajectories minimize acceleration changes
    - Lower jerk = less energy wasted on vibrations
    - Consistent motion = higher efficiency
    - Reduced actuator stress = longer system life
    """)
    
    # Simple energy calculation based on acceleration squared
    t = np.linspace(0, 5, 1000)
    
    # Different trajectory smoothness levels
    trajectories = {
        'Sharp corners': lambda t: np.where(t < 2.5, t, 5 - t),
        'Somewhat smooth': lambda t: 2.5 + 1.5 * np.sign(t - 2.5) * (1 - np.exp(-2 * np.abs(t - 2.5))),
        'Very smooth (spline)': lambda t: 2.5 + 1.5 * np.tanh(2 * (t - 2.5))
    }
    
    # Calculate energy metrics
    energy_results = {}
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    colors = ['red', 'orange', 'green']
    
    for i, (name, traj_func) in enumerate(trajectories.items()):
        dt = t[1] - t[0]
        pos = traj_func(t)
        vel = np.gradient(pos, dt)
        acc = np.gradient(vel, dt)
        jerk = np.gradient(acc, dt)
        
        # Energy metrics (simplified)
        kinetic_energy = 0.5 * vel**2  # Assume unit mass
        acceleration_energy = acc**2   # Proportional to motor torque squared
        jerk_energy = jerk**2         # Proportional to vibration energy
        
        total_energy = np.trapz(kinetic_energy + acceleration_energy + 0.1 * jerk_energy, t)
        energy_results[name] = total_energy
        
        # Plot trajectories
        ax1.plot(t, pos, color=colors[i], linewidth=3, label=name)
        
        # Plot energy over time
        ax2.plot(t, acceleration_energy + 0.1 * jerk_energy, color=colors[i], linewidth=3, label=f'{name} (Total: {total_energy:.1f})')
    
    ax1.set_title('Position Trajectories', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Position (m)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.set_title('Instantaneous Energy Consumption', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Energy Rate (J/s)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_ylim(0, 20)  # Limit for visibility
    
    plt.tight_layout()
    plt.savefig('/home/kalyan/Projects/omg-tools/spline_tutorials/energy_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Energy analysis saved as 'energy_analysis.png'")
    print(f"\nENERGY CONSUMPTION COMPARISON:")
    for name, energy in energy_results.items():
        print(f"  {name}: {energy:.1f} energy units")
    
    smooth_energy = energy_results['Very smooth (spline)']
    sharp_energy = energy_results['Sharp corners']
    savings = (sharp_energy - smooth_energy) / sharp_energy * 100
    
    print(f"\n💡 ENERGY SAVINGS: Smooth splines use {savings:.1f}% less energy!")

def spline_applications_preview():
    """
    Preview of where splines are used in various fields.
    """
    print("\n" + "=" * 60)
    print("SPLINES IN THE REAL WORLD")
    print("=" * 60)
    
    print("""
    SPLINES ARE EVERYWHERE! Here's where you'll find them:
    
    🚗 AUTOMOTIVE:
        - Autonomous vehicle path planning
        - Steering wheel profiles for comfort
        - Engine cam shaft profiles
    
    ✈️ AEROSPACE:
        - Aircraft wing shapes (B-spline surfaces)
        - Rocket trajectory optimization
        - Satellite attitude control
    
    🤖 ROBOTICS:
        - Robot arm motion planning
        - Drone trajectory generation
        - Walking gait optimization
    
    🏭 MANUFACTURING:
        - CNC machining tool paths
        - 3D printer motion control
        - Assembly line robot coordination
    
    🎮 COMPUTER GRAPHICS:
        - Animation curves (Bézier curves are special B-splines)
        - 3D modeling surfaces
        - Camera movement in games/films
    
    🏗️ CIVIL ENGINEERING:
        - Highway curve design
        - Bridge cable profiles
        - Pipeline routing
    
    The key insight: Wherever you need smooth, controllable curves, splines are the answer!
    """)

def animated_robot_following_trajectories():
    """
    Animation showing a robot following different trajectory types.
    """
    print("\n" + "=" * 60)
    print("ANIMATED ROBOT TRAJECTORY COMPARISON")
    print("=" * 60)
    
    print("""
    Let's see how a robot would actually move along different trajectory types:
    
    This animation shows:
    1. Linear trajectory: Sharp, jerky motion
    2. Smooth spline trajectory: Fluid, natural motion
    """)
    
    # Create trajectories
    t = np.linspace(0, 4, 200)
    
    # Linear trajectory with sharp corners
    def linear_path(t):
        x = np.where(t < 2, t * 2, 4 + (t-2) * 2)
        y = np.where(t < 1, t, np.where(t < 2, 1, np.where(t < 3, 1 + (t-2) * 2, 3)))
        return x, y
    
    # Smooth trajectory
    def smooth_path(t):
        x = t * 2 + 0.5 * np.sin(t * 2 * np.pi / 4)
        y = 1.5 + 1.5 * np.sin(t * np.pi / 4) * np.exp(-0.3 * t)
        return x, y
    
    x_linear, y_linear = linear_path(t)
    x_smooth, y_smooth = smooth_path(t)
    
    # Create animation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Initialize plots
    line_linear, = ax1.plot([], [], 'r-', alpha=0.3, label='Path')
    robot_linear, = ax1.plot([], [], 'ro', markersize=15, label='Robot')
    trail_linear, = ax1.plot([], [], 'r-', alpha=0.7, linewidth=2)
    
    line_smooth, = ax2.plot([], [], 'b-', alpha=0.3, label='Path')
    robot_smooth, = ax2.plot([], [], 'bo', markersize=15, label='Robot')
    trail_smooth, = ax2.plot([], [], 'b-', alpha=0.7, linewidth=2)
    
    # Set up axes
    ax1.set_xlim(-1, 9)
    ax1.set_ylim(-1, 4)
    ax1.set_title('Linear Trajectory (Jerky)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.set_xlim(-1, 9)
    ax2.set_ylim(-1, 4)
    ax2.set_title('Smooth Spline (Fluid)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    def animate(frame):
        # Current position
        i = frame
        if i < len(t):
            # Linear trajectory
            line_linear.set_data(x_linear, y_linear)
            robot_linear.set_data([x_linear[i]], [y_linear[i]])
            trail_linear.set_data(x_linear[:i+1], y_linear[:i+1])
            
            # Smooth trajectory
            line_smooth.set_data(x_smooth, y_smooth)
            robot_smooth.set_data([x_smooth[i]], [y_smooth[i]])
            trail_smooth.set_data(x_smooth[:i+1], y_smooth[:i+1])
            
        return line_linear, robot_linear, trail_linear, line_smooth, robot_smooth, trail_smooth
    
    # Create animation
    anim = FuncAnimation(fig, animate, frames=len(t), interval=50, blit=True, repeat=True)
    
    plt.tight_layout()
    
    # Save as GIF if possible
    try:
        anim.save('/home/kalyan/Projects/omg-tools/spline_tutorials/robot_trajectory_animation.gif', writer='pillow', fps=20)
        print("✓ Animation saved as 'robot_trajectory_animation.gif'")
    except:
        print("ℹ Animation created but couldn't save as GIF (pillow not available)")
    
    plt.show()
    
    print("""
    ANIMATION OBSERVATIONS:
    • Linear path: Robot makes sudden direction changes (sharp corners)
    • Smooth path: Robot moves fluidly with natural acceleration/deceleration
    • Real robots would struggle with the linear path due to physical constraints
    """)

def interactive_demo():
    """
    Simple interactive demonstration of spline properties.
    """
    print("\n" + "=" * 60)
    print("INTERACTIVE SPLINE PROPERTIES")
    print("=" * 60)
    
    print("""
    Let's explore key spline properties interactively:
    
    1. LOCAL CONTROL: Moving one control point affects only a local region
    2. SMOOTHNESS: Higher degree = smoother curves
    3. APPROXIMATION vs INTERPOLATION: Control points vs data points
    """)
    
    # Create interactive plot showing control point effects
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Example 1: Local control property
    from scipy.interpolate import splprep, splev
    
    # Original control points
    control_points = np.array([
        [0, 0], [2, 1], [4, 3], [6, 2], [8, 4], [10, 3]
    ])
    
    # Modified control points (move middle point)
    modified_points = control_points.copy()
    modified_points[2] = [4, 1]  # Move point down
    
    # Create B-splines
    tck1, u1 = splprep([control_points[:, 0], control_points[:, 1]], s=0, k=3)
    tck2, u2 = splprep([modified_points[:, 0], modified_points[:, 1]], s=0, k=3)
    
    u_fine = np.linspace(0, 1, 200)
    x1, y1 = splev(u_fine, tck1)
    x2, y2 = splev(u_fine, tck2)
    
    ax1.plot(x1, y1, 'b-', linewidth=3, label='Original spline')
    ax1.plot(x2, y2, 'r--', linewidth=3, label='Modified spline')
    ax1.plot(control_points[:, 0], control_points[:, 1], 'bo', markersize=8, label='Original control points')
    ax1.plot(modified_points[:, 0], modified_points[:, 1], 'ro', markersize=8, label='Modified control points')
    
    # Highlight the moved point
    ax1.plot([4, 4], [3, 1], 'g-', linewidth=2, alpha=0.7)
    ax1.annotate('Moved this point', xy=(4, 1), xytext=(5, 0.5),
                arrowprops=dict(arrowstyle='->', color='green'),
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))
    
    ax1.set_title('LOCAL CONTROL: Move One Point', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X Position')
    ax1.set_ylabel('Y Position')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Example 2: Degree effects on smoothness
    degrees = [1, 2, 3, 4]
    colors = ['red', 'orange', 'blue', 'purple']
    
    for degree, color in zip(degrees, colors):
        try:
            tck, u = splprep([control_points[:, 0], control_points[:, 1]], s=0, k=min(degree, len(control_points)-1))
            x_deg, y_deg = splev(u_fine, tck)
            ax2.plot(x_deg, y_deg, color=color, linewidth=3, label=f'Degree {degree}')
        except:
            pass  # Skip if degree too high
    
    ax2.plot(control_points[:, 0], control_points[:, 1], 'ko', markersize=8, label='Control points')
    ax2.set_title('DEGREE EFFECTS: Higher = Smoother', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X Position')
    ax2.set_ylabel('Y Position')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('/home/kalyan/Projects/omg-tools/spline_tutorials/spline_properties.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Spline properties demo saved as 'spline_properties.png'")
    
    print("""
    KEY OBSERVATIONS:
    1. LOCAL CONTROL: Only nearby region changes when you move a control point
    2. DEGREE EFFECTS: Higher degree = smoother curves, but more computation
    3. FLEXIBILITY: B-splines can approximate any smooth curve
    """)

def tutorial_summary():
    """
    Summarizes the key concepts and sets up for the next tutorial.
    """
    print("\n" + "=" * 80)
    print("TUTORIAL 1 SUMMARY")
    print("=" * 80)
    
    print("""
    🎯 WHAT YOU'VE LEARNED:
    
    1. CURVE TYPES COMPARISON:
       ✗ Linear interpolation: Fast but not smooth (sharp corners)
       ✗ Single polynomials: Smooth but oscillatory (Runge phenomenon)
       ✓ Cubic splines: Smooth and well-behaved
       ✓ B-splines: Most flexible with local control
    
    2. WHY SMOOTHNESS MATTERS:
       • Prevents infinite accelerations
       • Reduces actuator stress and energy consumption
       • Enables real-world implementation
       • Improves tracking accuracy
    
    3. SPLINE ADVANTAGES:
       • Local control property
       • Guaranteed smoothness (continuous derivatives)
       • Energy efficiency
       • Mathematical optimization friendliness
    
    4. REAL-WORLD APPLICATIONS:
       • Robotics motion planning (our main focus!)
       • Automotive path planning
       • Aerospace trajectory design
       • Manufacturing tool paths
       • Computer graphics and animation
    
    🚀 WHAT'S NEXT:
    In Tutorial 2, we'll dive into the mathematics:
    • How B-splines actually work (Cox-de Boor algorithm)
    • Knot vectors and basis functions
    • Control points vs curve points
    • Building your first B-spline from scratch
    
    💡 KEY INSIGHT:
    B-splines are the mathematical foundation that makes OMG-tools' smooth
    motion planning possible. Every trajectory you see is a B-spline under the hood!
    """)
    
    print(f"\n📁 Files created in this tutorial:")
    print(f"   • curve_comparison.png - Visual comparison of curve types")
    print(f"   • smoothness_importance.png - Why derivatives matter")
    print(f"   • energy_analysis.png - Energy efficiency comparison")
    print(f"   • spline_properties.png - Local control demonstration")

if __name__ == "__main__":
    # Set up nice plotting
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['font.size'] = 12
    
    # Run the tutorial
    introduction_to_curves()
    demonstrate_curve_types()
    why_smoothness_matters_robotics()
    energy_analysis()
    spline_applications_preview()
    animated_robot_following_trajectories()
    interactive_demo()
    tutorial_summary()
    
    print("\n" + "=" * 80)
    print("🎉 TUTORIAL 1 COMPLETE!")
    print("=" * 80)
    print("""
    Ready for the next step? Run:
    python3 bspline_math_tutorial.py
    
    Questions or stuck? Check the troubleshooting guide:
    python3 spline_debugging_guide.py
    """)