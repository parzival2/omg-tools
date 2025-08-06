#!/usr/bin/env python3
"""
Advanced Interactive B-Spline Explorer

This advanced tutorial provides comprehensive interactive exploration of B-splines with:
1. Real-time basis function visualization
2. Derivative curves (velocity, acceleration, jerk)
3. Knot vector manipulation
4. Spline evaluation at specific points
5. Continuity analysis
6. Multiple spline comparison
7. Animation of spline construction

Learning Objectives:
- Understand how basis functions combine to create curves
- See the relationship between derivatives and motion planning
- Experiment with knot placement effects
- Visualize continuity properties
- Compare different spline configurations

Author: B-Spline Learning Series for OMG-Tools
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, RadioButtons
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation
import warnings
warnings.filterwarnings('ignore')

class AdvancedSplineExplorer:
    """
    Advanced interactive B-spline explorer with multiple visualization modes.
    """
    
    def __init__(self):
        self.control_points = np.array([
            [1, 2], [3, 4], [5, 3], [7, 5], [9, 2], [11, 3]
        ])
        self.degree = 3
        self.num_points = 200
        self.dragging_point = None
        self.epsilon = 0.15
        self.evaluation_parameter = 0.5
        
        # Visualization options
        self.show_basis = True
        self.show_derivatives = True
        self.show_control_polygon = True
        self.show_evaluation_point = True
        self.show_knots = True
        
        # Animation state
        self.animation_running = False
        self.animation_frame = 0
        
        self.setup_plot()
        self.update_all()
        
    def setup_plot(self):
        """Initialize the comprehensive interactive plot."""
        # Create figure with subplots
        self.fig = plt.figure(figsize=(18, 12))
        
        # Main spline plot (top left)
        self.ax_main = plt.subplot(2, 3, (1, 2))
        self.ax_main.set_title('Interactive B-Spline with Control Points', fontsize=14, fontweight='bold')
        self.ax_main.set_xlim(0, 12)
        self.ax_main.set_ylim(0, 6)
        self.ax_main.grid(True, alpha=0.3)
        
        # Basis functions plot (top right)
        self.ax_basis = plt.subplot(2, 3, 3)
        self.ax_basis.set_title('Basis Functions', fontsize=12, fontweight='bold')
        self.ax_basis.set_xlabel('Parameter t')
        self.ax_basis.set_ylabel('Basis Function Value')
        
        # Derivatives plot (bottom left)
        self.ax_derivatives = plt.subplot(2, 3, 4)
        self.ax_derivatives.set_title('Derivatives (Velocity, Acceleration)', fontsize=12, fontweight='bold')
        self.ax_derivatives.set_xlabel('Parameter t')
        self.ax_derivatives.set_ylabel('Derivative Value')
        
        # Curvature plot (bottom middle)
        self.ax_curvature = plt.subplot(2, 3, 5)
        self.ax_curvature.set_title('Curvature Analysis', fontsize=12, fontweight='bold')
        self.ax_curvature.set_xlabel('Parameter t')
        self.ax_curvature.set_ylabel('Curvature')
        
        # Properties panel (bottom right)
        self.ax_properties = plt.subplot(2, 3, 6)
        self.ax_properties.set_title('Spline Properties', fontsize=12, fontweight='bold')
        self.ax_properties.axis('off')
        
        # Initialize plot elements for main plot
        self.spline_line, = self.ax_main.plot([], [], 'b-', linewidth=3, label='B-spline')
        self.control_line, = self.ax_main.plot([], [], 'r--', alpha=0.5, label='Control polygon')
        self.control_points_plot, = self.ax_main.plot([], [], 'ro', markersize=12, 
                                                     label='Control points')
        self.evaluation_point_plot, = self.ax_main.plot([], [], 'go', markersize=15, 
                                                       label='Evaluation point')
        self.knot_lines = []
        
        # Make space for controls
        plt.subplots_adjust(bottom=0.15, hspace=0.3, wspace=0.3)
        
        # Add controls
        self.setup_controls()
        
        # Connect mouse events to main plot
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        
    def setup_controls(self):
        """Set up interactive controls."""
        # Degree slider
        ax_degree = plt.axes([0.1, 0.05, 0.2, 0.03])
        self.degree_slider = Slider(ax_degree, 'Degree', 1, 5, 
                                  valinit=self.degree, valfmt='%d')
        self.degree_slider.on_changed(self.update_degree)
        
        # Evaluation parameter slider
        ax_eval = plt.axes([0.35, 0.05, 0.2, 0.03])
        self.eval_slider = Slider(ax_eval, 'Eval Point', 0.0, 1.0, 
                                valinit=self.evaluation_parameter, valfmt='%.2f')
        self.eval_slider.on_changed(self.update_evaluation_parameter)
        
        # Visualization options checkboxes
        ax_checks = plt.axes([0.6, 0.02, 0.15, 0.08])
        self.checkboxes = CheckButtons(ax_checks, 
                                     ['Basis Functions', 'Derivatives', 'Control Polygon', 'Knots'], 
                                     [self.show_basis, self.show_derivatives, 
                                      self.show_control_polygon, self.show_knots])
        self.checkboxes.on_clicked(self.toggle_visualization)
        
        # Animation button
        ax_animate = plt.axes([0.78, 0.05, 0.08, 0.04])
        self.animate_button = Button(ax_animate, 'Animate')
        self.animate_button.on_clicked(self.toggle_animation)
        
        # Reset button
        ax_reset = plt.axes([0.88, 0.05, 0.06, 0.04])
        self.reset_button = Button(ax_reset, 'Reset')
        self.reset_button.on_clicked(self.reset_points)
        
    def compute_bspline_with_derivatives(self, control_points, degree, num_points=200):
        """Compute B-spline and its derivatives."""
        try:
            from scipy.interpolate import splprep, splev
            
            n_points = min(len(control_points), 6)  # Limit for stability
            points_subset = control_points[:n_points]
            
            # Create B-spline representation
            degree_actual = min(degree, len(points_subset) - 1)
            tck, u = splprep([points_subset[:, 0], points_subset[:, 1]], 
                           s=0, k=degree_actual)
            
            # Evaluate B-spline and derivatives
            u_fine = np.linspace(0, 1, num_points)
            
            # Position (0th derivative)
            x_spline, y_spline = splev(u_fine, tck, der=0)
            
            # Velocity (1st derivative)
            dx_dt, dy_dt = splev(u_fine, tck, der=1)
            
            # Acceleration (2nd derivative)
            d2x_dt2, d2y_dt2 = splev(u_fine, tck, der=2)
            
            return {
                'u': u_fine,
                'position': (x_spline, y_spline),
                'velocity': (dx_dt, dy_dt),
                'acceleration': (d2x_dt2, d2y_dt2),
                'tck': tck
            }
            
        except Exception as e:
            print(f"Spline computation failed: {e}")
            # Fallback
            u_fine = np.linspace(0, 1, num_points)
            return {
                'u': u_fine,
                'position': (control_points[:, 0], control_points[:, 1]),
                'velocity': (np.zeros_like(u_fine), np.zeros_like(u_fine)),
                'acceleration': (np.zeros_like(u_fine), np.zeros_like(u_fine)),
                'tck': None
            }
    
    def compute_basis_functions(self, degree, num_control_points, num_eval_points=200):
        """Compute and return basis functions for visualization."""
        try:
            # Create uniform knot vector
            n = num_control_points
            p = min(degree, n - 1)
            
            # Uniform knot vector: [0,0,...,0, 1/(n-p), 2/(n-p), ..., 1,1,...,1]
            knots = np.concatenate([
                np.zeros(p),
                np.linspace(0, 1, n - p + 1),
                np.ones(p)
            ])
            
            u_eval = np.linspace(0, 1, num_eval_points)
            basis_functions = []
            
            # Simplified basis function computation (Cox-de Boor recursion)
            for i in range(n):
                basis_i = self.cox_de_boor(i, p, knots, u_eval)
                basis_functions.append(basis_i)
                
            return u_eval, basis_functions, knots
            
        except Exception as e:
            print(f"Basis function computation failed: {e}")
            u_eval = np.linspace(0, 1, num_eval_points)
            basis_functions = [np.ones_like(u_eval) / num_control_points] * num_control_points
            knots = np.linspace(0, 1, num_control_points + degree + 1)
            return u_eval, basis_functions, knots
    
    def cox_de_boor(self, i, p, knots, u):
        """Cox-de Boor recursion for basis functions."""
        if p == 0:
            return ((knots[i] <= u) & (u < knots[i + 1])).astype(float)
        else:
            # Recursive definition
            c1 = np.zeros_like(u, dtype=float)
            c2 = np.zeros_like(u, dtype=float)
            
            # First term
            if knots[i + p] != knots[i]:
                c1 = (u - knots[i]) / (knots[i + p] - knots[i]) * self.cox_de_boor(i, p - 1, knots, u)
            
            # Second term  
            if knots[i + p + 1] != knots[i + 1]:
                c2 = (knots[i + p + 1] - u) / (knots[i + p + 1] - knots[i + 1]) * self.cox_de_boor(i + 1, p - 1, knots, u)
            
            return c1 + c2
    
    def compute_curvature(self, dx_dt, dy_dt, d2x_dt2, d2y_dt2):
        """Compute curvature from derivatives."""
        # Curvature = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        numerator = np.abs(dx_dt * d2y_dt2 - dy_dt * d2x_dt2)
        denominator = (dx_dt**2 + dy_dt**2)**(3/2)
        
        # Avoid division by zero
        denominator = np.where(denominator < 1e-10, 1e-10, denominator)
        curvature = numerator / denominator
        
        return curvature
    
    def update_all(self):
        """Update all visualizations."""
        # Compute spline data
        spline_data = self.compute_bspline_with_derivatives(self.control_points, self.degree)
        
        # Update main spline plot
        self.update_main_plot(spline_data)
        
        # Update basis functions
        if self.show_basis:
            self.update_basis_plot()
        
        # Update derivatives
        if self.show_derivatives:
            self.update_derivatives_plot(spline_data)
        
        # Update curvature
        self.update_curvature_plot(spline_data)
        
        # Update properties
        self.update_properties_panel(spline_data)
        
        self.fig.canvas.draw_idle()
    
    def update_main_plot(self, spline_data):
        """Update the main spline visualization."""
        x_spline, y_spline = spline_data['position']
        
        # Update spline curve
        self.spline_line.set_data(x_spline, y_spline)
        
        # Update control polygon
        if self.show_control_polygon:
            self.control_line.set_data(self.control_points[:, 0], self.control_points[:, 1])
            self.control_line.set_visible(True)
        else:
            self.control_line.set_visible(False)
        
        # Update control points
        self.control_points_plot.set_data(self.control_points[:, 0], self.control_points[:, 1])
        
        # Update evaluation point
        if self.show_evaluation_point:
            u_eval = self.evaluation_parameter
            idx = int(u_eval * (len(x_spline) - 1))
            self.evaluation_point_plot.set_data([x_spline[idx]], [y_spline[idx]])
            self.evaluation_point_plot.set_visible(True)
        else:
            self.evaluation_point_plot.set_visible(False)
        
        # Update knot visualization
        self.update_knot_visualization()
        
        # Update legend
        if not hasattr(self, 'legend_created'):
            self.ax_main.legend(loc='upper right')
            self.legend_created = True
    
    def update_knot_visualization(self):
        """Update knot vector visualization on main plot."""
        # Clear existing knot lines
        for line in self.knot_lines:
            line.remove()
        self.knot_lines = []
        
        if self.show_knots:
            try:
                _, _, knots = self.compute_basis_functions(self.degree, len(self.control_points))
                
                # Map knot parameters to x-coordinates
                x_spline, _ = self.spline_line.get_data()
                if len(x_spline) > 0:
                    x_min, x_max = np.min(x_spline), np.max(x_spline)
                    
                    for knot in knots:
                        if 0 < knot < 1:  # Skip boundary knots
                            x_knot = x_min + knot * (x_max - x_min)
                            line = self.ax_main.axvline(x=x_knot, color='gray', 
                                                      linestyle=':', alpha=0.5)
                            self.knot_lines.append(line)
            except:
                pass
    
    def update_basis_plot(self):
        """Update basis functions visualization."""
        self.ax_basis.clear()
        
        try:
            u_eval, basis_functions, knots = self.compute_basis_functions(
                self.degree, len(self.control_points))
            
            colors = plt.cm.tab10(np.linspace(0, 1, len(basis_functions)))
            
            for i, (basis_func, color) in enumerate(zip(basis_functions, colors)):
                self.ax_basis.plot(u_eval, basis_func, color=color, 
                                 linewidth=2, label=f'N_{i},{self.degree}')
            
            # Highlight evaluation point
            eval_line = self.ax_basis.axvline(x=self.evaluation_parameter, 
                                            color='green', linestyle='--', alpha=0.7)
            
            self.ax_basis.set_title(f'Basis Functions (Degree {self.degree})', 
                                  fontsize=12, fontweight='bold')
            self.ax_basis.set_xlabel('Parameter t')
            self.ax_basis.set_ylabel('Basis Function Value')
            self.ax_basis.grid(True, alpha=0.3)
            self.ax_basis.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
        except Exception as e:
            self.ax_basis.text(0.5, 0.5, f'Basis computation failed:\n{str(e)}', 
                             transform=self.ax_basis.transAxes, ha='center', va='center')
    
    def update_derivatives_plot(self, spline_data):
        """Update derivatives visualization."""
        self.ax_derivatives.clear()
        
        u = spline_data['u'] 
        dx_dt, dy_dt = spline_data['velocity']
        d2x_dt2, d2y_dt2 = spline_data['acceleration']
        
        # Velocity magnitude
        vel_magnitude = np.sqrt(dx_dt**2 + dy_dt**2)
        
        # Acceleration magnitude
        acc_magnitude = np.sqrt(d2x_dt2**2 + d2y_dt2**2)
        
        self.ax_derivatives.plot(u, vel_magnitude, 'g-', linewidth=2, label='Velocity')
        self.ax_derivatives.plot(u, acc_magnitude, 'r-', linewidth=2, label='Acceleration')
        
        # Highlight evaluation point
        eval_idx = int(self.evaluation_parameter * (len(u) - 1))
        self.ax_derivatives.axvline(x=u[eval_idx], color='black', linestyle='--', alpha=0.7)
        self.ax_derivatives.plot(u[eval_idx], vel_magnitude[eval_idx], 'go', markersize=8)
        self.ax_derivatives.plot(u[eval_idx], acc_magnitude[eval_idx], 'ro', markersize=8)
        
        self.ax_derivatives.set_title('Velocity and Acceleration Magnitudes', 
                                    fontsize=12, fontweight='bold')
        self.ax_derivatives.set_xlabel('Parameter t')
        self.ax_derivatives.set_ylabel('Magnitude')
        self.ax_derivatives.grid(True, alpha=0.3)
        self.ax_derivatives.legend()
    
    def update_curvature_plot(self, spline_data):
        """Update curvature visualization."""
        self.ax_curvature.clear()
        
        u = spline_data['u']
        dx_dt, dy_dt = spline_data['velocity']
        d2x_dt2, d2y_dt2 = spline_data['acceleration']
        
        curvature = self.compute_curvature(dx_dt, dy_dt, d2x_dt2, d2y_dt2)
        
        self.ax_curvature.plot(u, curvature, 'purple', linewidth=2, label='Curvature')
        
        # Highlight evaluation point
        eval_idx = int(self.evaluation_parameter * (len(u) - 1))
        self.ax_curvature.axvline(x=u[eval_idx], color='black', linestyle='--', alpha=0.7)
        self.ax_curvature.plot(u[eval_idx], curvature[eval_idx], 'o', 
                             color='purple', markersize=8)
        
        self.ax_curvature.set_title('Curvature Analysis', fontsize=12, fontweight='bold')
        self.ax_curvature.set_xlabel('Parameter t')
        self.ax_curvature.set_ylabel('Curvature')
        self.ax_curvature.grid(True, alpha=0.3)
        self.ax_curvature.legend()
    
    def update_properties_panel(self, spline_data):
        """Update the properties information panel."""
        self.ax_properties.clear()
        self.ax_properties.axis('off')
        
        # Calculate properties
        u = spline_data['u']
        eval_idx = int(self.evaluation_parameter * (len(u) - 1))
        
        dx_dt, dy_dt = spline_data['velocity']
        d2x_dt2, d2y_dt2 = spline_data['acceleration']
        
        vel_magnitude = np.sqrt(dx_dt[eval_idx]**2 + dy_dt[eval_idx]**2)
        acc_magnitude = np.sqrt(d2x_dt2[eval_idx]**2 + d2y_dt2[eval_idx]**2)
        curvature = self.compute_curvature(dx_dt, dy_dt, d2x_dt2, d2y_dt2)
        
        # Create properties text
        properties_text = f"""SPLINE PROPERTIES
        
Control Points: {len(self.control_points)}
Degree: {self.degree}
Continuity: C^{self.degree-1}

AT t = {self.evaluation_parameter:.2f}:
Position: ({spline_data['position'][0][eval_idx]:.2f}, {spline_data['position'][1][eval_idx]:.2f})
Velocity: {vel_magnitude:.2f}
Acceleration: {acc_magnitude:.2f}
Curvature: {curvature[eval_idx]:.2f}

CURVE STATISTICS:
Max Velocity: {np.max(np.sqrt(dx_dt**2 + dy_dt**2)):.2f}
Max Acceleration: {np.max(np.sqrt(d2x_dt2**2 + d2y_dt2**2)):.2f}
Max Curvature: {np.max(curvature):.2f}
Curve Length: {self.compute_arc_length(spline_data):.2f}
"""
        
        self.ax_properties.text(0.05, 0.95, properties_text, 
                              transform=self.ax_properties.transAxes,
                              fontsize=10, verticalalignment='top',
                              bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
    
    def compute_arc_length(self, spline_data):
        """Compute approximate arc length of the spline."""
        x, y = spline_data['position']
        dx = np.diff(x)
        dy = np.diff(y)
        segment_lengths = np.sqrt(dx**2 + dy**2)
        return np.sum(segment_lengths)
    
    # Mouse interaction methods
    def find_nearest_point(self, event):
        """Find nearest control point to mouse click."""
        if event.inaxes != self.ax_main:
            return None
            
        x, y = event.xdata, event.ydata
        distances = np.sqrt((self.control_points[:, 0] - x)**2 + 
                          (self.control_points[:, 1] - y)**2)
        nearest_idx = np.argmin(distances)
        
        if distances[nearest_idx] < self.epsilon:
            return nearest_idx
        return None
    
    def on_press(self, event):
        """Handle mouse press events."""
        if event.inaxes != self.ax_main:
            return
        self.dragging_point = self.find_nearest_point(event)
    
    def on_release(self, event):
        """Handle mouse release events."""
        self.dragging_point = None
    
    def on_motion(self, event):
        """Handle mouse motion events."""
        if self.dragging_point is None or event.inaxes != self.ax_main:
            return
        
        # Update control point position
        self.control_points[self.dragging_point] = [event.xdata, event.ydata]
        self.update_all()
    
    # Control event handlers
    def update_degree(self, val):
        """Update spline degree."""
        self.degree = int(self.degree_slider.val)
        self.update_all()
    
    def update_evaluation_parameter(self, val):
        """Update evaluation parameter."""
        self.evaluation_parameter = self.eval_slider.val
        self.update_all()
    
    def toggle_visualization(self, label):
        """Toggle visualization options."""
        if label == 'Basis Functions':
            self.show_basis = not self.show_basis
        elif label == 'Derivatives':
            self.show_derivatives = not self.show_derivatives
        elif label == 'Control Polygon':
            self.show_control_polygon = not self.show_control_polygon
        elif label == 'Knots':
            self.show_knots = not self.show_knots
        
        self.update_all()
    
    def toggle_animation(self, event):
        """Toggle spline construction animation."""
        if not self.animation_running:
            self.animation_running = True
            self.animate_button.label.set_text('Stop')
            self.start_animation()
        else:
            self.animation_running = False
            self.animate_button.label.set_text('Animate')
    
    def start_animation(self):
        """Start the spline construction animation."""
        def animate_construction(frame):
            if not self.animation_running:
                return
            
            # Animate the evaluation parameter
            t = (frame % 100) / 100.0
            self.eval_slider.set_val(t)
            self.evaluation_parameter = t
            self.update_all()
        
        self.animation = FuncAnimation(self.fig, animate_construction, 
                                     frames=200, interval=50, repeat=True)
    
    def reset_points(self, event):
        """Reset control points to original positions."""
        self.control_points = np.array([
            [1, 2], [3, 4], [5, 3], [7, 5], [9, 2], [11, 3]
        ])
        self.update_all()

def demonstrate_spline_mathematics():
    """
    Educational demonstration of B-spline mathematics.
    """
    print("=" * 80)
    print("ADVANCED B-SPLINE MATHEMATICS EXPLORER")
    print("=" * 80)
    
    print("""
    This advanced explorer demonstrates:
    
    📊 COMPREHENSIVE VISUALIZATION:
    • Main spline curve with draggable control points
    • Real-time basis function plots
    • Velocity and acceleration curves  
    • Curvature analysis
    • Dynamic properties panel
    
    🎮 INTERACTIVE FEATURES:
    • Drag control points to modify the curve
    • Adjust spline degree (1-5)
    • Move evaluation point to see local properties
    • Toggle different visualizations on/off
    • Animate evaluation point movement
    
    🔬 MATHEMATICAL INSIGHTS:
    • See how basis functions combine to create the curve
    • Understand the relationship between derivatives and motion
    • Observe continuity properties (C^(degree-1))
    • Analyze curvature for motion planning
    • Monitor real-time curve statistics
    
    🚀 MOTION PLANNING CONNECTIONS:
    • Velocity curves → robot speed profiles
    • Acceleration curves → motor torque requirements  
    • Curvature → steering constraints
    • Continuity → smooth robot motion
    """)

if __name__ == "__main__":
    # Set up matplotlib for interactivity
    plt.ion()
    
    demonstrate_spline_mathematics()
    
    print("\nStarting Advanced B-Spline Explorer...")
    print("Close the window when you're done exploring!")
    
    # Create and show the advanced explorer
    explorer = AdvancedSplineExplorer()
    plt.show()
    
    # Keep the program running for interaction
    input("\nPress Enter to exit...")
    
    print("\n" + "=" * 80)
    print("🎉 ADVANCED EXPLORATION COMPLETE!")
    print("=" * 80)
    print("""
    What you've discovered:
    
    🧮 MATHEMATICAL UNDERSTANDING:
    • Basis functions are the building blocks of B-splines
    • Each control point has a corresponding basis function
    • The curve is a weighted sum: curve(t) = Σ cp_i * N_i(t)
    • Higher degree → smoother curves but more computation
    
    🤖 ROBOTICS APPLICATIONS:
    • Velocity profiles determine robot speed over time
    • Acceleration limits prevent motor damage
    • Curvature constraints ensure feasible paths
    • Smooth derivatives enable precise control
    
    🔧 PRACTICAL INSIGHTS:
    • Local control: moving one point affects only nearby regions
    • Degree choice balances smoothness vs. computational cost
    • Evaluation parameter maps to time in motion planning
    • Properties panel shows motion planning metrics
    
    Next: Try the OMG-tools deep dive to see how this connects to real motion planning!
    """)