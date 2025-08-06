#!/usr/bin/env python3
"""
Interactive B-Spline Editor

This demonstrates several approaches to creating interactive spline editors:
1. Matplotlib with draggable points
2. Matplotlib with click-to-add/move points  
3. Jupyter widgets (if available)
4. Web-based alternatives overview

Learning Objectives:
- Experience hands-on spline manipulation
- Understand how control points affect curve shape
- See local control property in action
- Experiment with different spline degrees

Author: B-Spline Learning Series for OMG-Tools
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Circle
import warnings
warnings.filterwarnings('ignore')

class InteractiveSplineEditor:
    """
    Interactive spline editor using matplotlib with draggable control points.
    """
    
    def __init__(self, initial_points=None, degree=3):
        self.degree = degree
        self.dragging_point = None
        self.epsilon = 0.1  # Tolerance for point selection
        
        # Default control points if none provided
        if initial_points is None:
            self.control_points = np.array([
                [1, 2], [3, 4], [5, 3], [7, 5], [9, 2]
            ])
        else:
            self.control_points = np.array(initial_points)
        
        self.setup_plot()
        self.update_spline()
        
    def setup_plot(self):
        """Initialize the interactive plot."""
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        
        # Make room for sliders
        plt.subplots_adjust(bottom=0.2)
        
        # Initialize plot elements
        self.spline_line, = self.ax.plot([], [], 'b-', linewidth=3, label='B-spline')
        self.control_line, = self.ax.plot([], [], 'r--', alpha=0.5, label='Control polygon')
        self.control_points_plot, = self.ax.plot([], [], 'ro', markersize=10, 
                                                label='Control points (drag me!)')
        
        # Set up the plot
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(0, 6)
        self.ax.grid(True, alpha=0.3)
        self.ax.legend()
        self.ax.set_title('Interactive B-Spline Editor\n(Drag red points to modify spline)', 
                         fontsize=14, fontweight='bold')
        
        # Add degree slider
        ax_degree = plt.axes([0.2, 0.05, 0.5, 0.03])
        self.degree_slider = Slider(ax_degree, 'Degree', 1, min(4, len(self.control_points)-1), 
                                  valinit=self.degree, valfmt='%d')
        self.degree_slider.on_changed(self.update_degree)
        
        # Add reset button
        ax_reset = plt.axes([0.8, 0.05, 0.1, 0.04])
        self.reset_button = Button(ax_reset, 'Reset')
        self.reset_button.on_clicked(self.reset_points)
        
        # Connect mouse events
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        
        # Add instructions
        self.ax.text(0.02, 0.98, 
                    'Instructions:\n• Drag red points to modify spline\n• Use degree slider to change smoothness\n• Click Reset to restore original points',
                    transform=self.ax.transAxes, fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
        
    def compute_bspline(self, control_points, degree, num_points=200):
        """Compute B-spline curve from control points."""
        try:
            from scipy.interpolate import splprep, splev
            
            # Create B-spline representation
            tck, u = splprep([control_points[:, 0], control_points[:, 1]], 
                           s=0, k=min(degree, len(control_points)-1))
            
            # Evaluate B-spline
            u_fine = np.linspace(0, 1, num_points)
            x_spline, y_spline = splev(u_fine, tck)
            
            return x_spline, y_spline
            
        except Exception as e:
            # Fallback to linear interpolation if B-spline fails
            print(f"B-spline computation failed: {e}")
            return control_points[:, 0], control_points[:, 1]
    
    def update_spline(self):
        """Update the spline curve based on current control points."""
        x_spline, y_spline = self.compute_bspline(self.control_points, self.degree)
        
        # Update spline curve
        self.spline_line.set_data(x_spline, y_spline)
        
        # Update control polygon (lines connecting control points)
        self.control_line.set_data(self.control_points[:, 0], self.control_points[:, 1])
        
        # Update control points
        self.control_points_plot.set_data(self.control_points[:, 0], self.control_points[:, 1])
        
        # Redraw
        self.fig.canvas.draw_idle()
        
    def find_nearest_point(self, event):
        """Find the nearest control point to the mouse click."""
        if event.inaxes != self.ax:
            return None
            
        # Convert event coordinates to data coordinates
        x, y = event.xdata, event.ydata
        
        # Find nearest control point
        distances = np.sqrt((self.control_points[:, 0] - x)**2 + 
                          (self.control_points[:, 1] - y)**2)
        nearest_idx = np.argmin(distances)
        
        if distances[nearest_idx] < self.epsilon:
            return nearest_idx
        return None
        
    def on_press(self, event):
        """Handle mouse press events."""
        if event.inaxes != self.ax:
            return
            
        self.dragging_point = self.find_nearest_point(event)
        
    def on_release(self, event):
        """Handle mouse release events."""
        self.dragging_point = None
        
    def on_motion(self, event):
        """Handle mouse motion events."""
        if self.dragging_point is None or event.inaxes != self.ax:
            return
            
        # Update the position of the dragged point
        self.control_points[self.dragging_point] = [event.xdata, event.ydata]
        self.update_spline()
        
    def update_degree(self, val):
        """Update spline degree from slider."""
        self.degree = int(self.degree_slider.val)
        self.update_spline()
        
    def reset_points(self, event):
        """Reset control points to original positions."""
        self.control_points = np.array([
            [1, 2], [3, 4], [5, 3], [7, 5], [9, 2]
        ])
        self.update_spline()

class ClickToAddSplineEditor:
    """
    Alternative spline editor where you click to add/remove points.
    """
    
    def __init__(self):
        self.control_points = []
        self.degree = 3
        self.setup_plot()
        
    def setup_plot(self):
        """Initialize the plot for click-to-add editor."""
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        
        # Initialize plot elements
        self.spline_line, = self.ax.plot([], [], 'b-', linewidth=3, label='B-spline')
        self.control_points_plot, = self.ax.plot([], [], 'ro', markersize=10, 
                                                label='Control points')
        
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(0, 6)
        self.ax.grid(True, alpha=0.3)
        self.ax.legend()
        self.ax.set_title('Click-to-Add B-Spline Editor\n(Left click: add point, Right click: remove nearest)', 
                         fontsize=14, fontweight='bold')
        
        # Connect mouse events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        
        # Instructions
        self.ax.text(0.02, 0.98, 
                    'Instructions:\n• Left click: Add control point\n• Right click: Remove nearest point\n• Need at least 4 points for degree 3 spline',
                    transform=self.ax.transAxes, fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
        
    def on_click(self, event):
        """Handle mouse click events."""
        if event.inaxes != self.ax:
            return
            
        if event.button == 1:  # Left click - add point
            self.control_points.append([event.xdata, event.ydata])
            print(f"Added point at ({event.xdata:.2f}, {event.ydata:.2f})")
            
        elif event.button == 3 and len(self.control_points) > 0:  # Right click - remove point
            # Find nearest point and remove it
            points = np.array(self.control_points)
            distances = np.sqrt((points[:, 0] - event.xdata)**2 + 
                              (points[:, 1] - event.ydata)**2)
            nearest_idx = np.argmin(distances)
            removed_point = self.control_points.pop(nearest_idx)
            print(f"Removed point at ({removed_point[0]:.2f}, {removed_point[1]:.2f})")
            
        self.update_spline()
        
    def update_spline(self):
        """Update the spline based on current points."""
        if len(self.control_points) < 2:
            # Not enough points for a spline
            self.spline_line.set_data([], [])
            self.control_points_plot.set_data([], [])
            
        elif len(self.control_points) < 4:
            # Not enough points for degree 3, just connect with lines
            points = np.array(self.control_points)
            self.spline_line.set_data(points[:, 0], points[:, 1])
            self.control_points_plot.set_data(points[:, 0], points[:, 1])
            
        else:
            # Compute B-spline
            try:
                from scipy.interpolate import splprep, splev
                points = np.array(self.control_points)
                
                tck, u = splprep([points[:, 0], points[:, 1]], s=0, k=3)
                u_fine = np.linspace(0, 1, 200)
                x_spline, y_spline = splev(u_fine, tck)
                
                self.spline_line.set_data(x_spline, y_spline)
                self.control_points_plot.set_data(points[:, 0], points[:, 1])
                
            except Exception as e:
                print(f"Spline computation failed: {e}")
                points = np.array(self.control_points)
                self.spline_line.set_data(points[:, 0], points[:, 1])
                self.control_points_plot.set_data(points[:, 0], points[:, 1])
        
        self.fig.canvas.draw_idle()

def demonstrate_alternative_approaches():
    """
    Demonstrates alternative approaches for interactive spline editing.
    """
    print("=" * 80)
    print("ALTERNATIVE INTERACTIVE APPROACHES")
    print("=" * 80)
    
    print("""
    MATPLOTLIB LIMITATIONS:
    While matplotlib can handle basic interactivity, it has limitations:
    • Performance degrades with complex interactions
    • Limited UI components (sliders, buttons)
    • Not ideal for touch/mobile interfaces
    • Animation can be jerky
    
    BETTER ALTERNATIVES:
    
    1. JUPYTER WIDGETS (ipywidgets):
       - Rich interactive widgets in Jupyter notebooks
       - Smooth real-time updates
       - Easy to combine multiple controls
       
    2. PLOTLY + DASH:
       - Web-based interactive plots
       - Smooth animations and interactions
       - Can create full web applications
       - Touch-friendly
       
    3. BOKEH:
       - Interactive web plots
       - Real-time streaming data support
       - Custom JavaScript callbacks
       
    4. CUSTOM WEB APP:
       - HTML5 Canvas or WebGL
       - Maximum control and performance
       - Can integrate with web frameworks
       
    5. DESKTOP GUI (tkinter, PyQt, etc.):
       - Native desktop performance
       - Rich widget sets
       - Better for complex applications
    """)

def create_jupyter_widget_example():
    """
    Example of how to create interactive splines in Jupyter notebooks.
    """
    print("\n" + "=" * 60)
    print("JUPYTER WIDGETS EXAMPLE CODE")
    print("=" * 60)
    
    jupyter_code = '''
# For Jupyter notebooks - much smoother interaction!
import ipywidgets as widgets
from IPython.display import display
import plotly.graph_objects as go
from plotly.subplots import make_subplots

@widgets.interact
def interactive_spline(
    point1_x=widgets.FloatSlider(min=0, max=10, value=1, description='P1 X'),
    point1_y=widgets.FloatSlider(min=0, max=6, value=2, description='P1 Y'),
    point2_x=widgets.FloatSlider(min=0, max=10, value=3, description='P2 X'),
    point2_y=widgets.FloatSlider(min=0, max=6, value=4, description='P2 Y'),
    point3_x=widgets.FloatSlider(min=0, max=10, value=5, description='P3 X'),
    point3_y=widgets.FloatSlider(min=0, max=6, value=3, description='P3 Y'),
    degree=widgets.IntSlider(min=1, max=3, value=3, description='Degree')
):
    control_points = np.array([[point1_x, point1_y], [point2_x, point2_y], [point3_x, point3_y]])
    
    # Compute and plot spline
    # ... (spline computation code)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_spline, y=y_spline, name='B-spline'))
    fig.add_trace(go.Scatter(x=control_points[:,0], y=control_points[:,1], 
                           mode='markers', name='Control Points'))
    fig.show()
'''
    
    print("Here's how you'd create a much smoother interactive spline editor in Jupyter:")
    print(jupyter_code)
    
    print("""
    ADVANTAGES OF JUPYTER WIDGETS:
    • Smooth real-time updates
    • No mouse event handling needed  
    • Multiple synchronized controls
    • Works great with Plotly for beautiful plots
    • Perfect for educational/research use
    """)

def create_web_app_example():
    """
    Example of a web-based interactive spline editor.
    """
    print("\n" + "=" * 60)
    print("WEB-BASED INTERACTIVE SPLINE EDITOR")
    print("=" * 60)
    
    print("""
    For the smoothest experience, consider a web-based approach:
    
    PLOTLY DASH EXAMPLE:
    """)
    
    dash_code = '''
import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go

app = dash.Dash(__name__)

app.layout = html.Div([
    dcc.Graph(id='spline-plot'),
    html.Div([
        html.Label('Drag the points on the plot to modify the spline!'),
        dcc.Slider(id='degree-slider', min=1, max=4, value=3, 
                  marks={i: str(i) for i in range(1, 5)})
    ])
])

@callback(
    Output('spline-plot', 'figure'),
    Input('spline-plot', 'relayoutData'),
    Input('degree-slider', 'value')
)
def update_spline(relayoutData, degree):
    # Extract control point positions from user interactions
    # Compute B-spline
    # Return updated figure
    
    fig = go.Figure()
    # Add spline trace with draggable points
    fig.add_trace(go.Scatter(
        x=x_spline, y=y_spline, name='B-spline',
        mode='lines+markers'
    ))
    return fig

if __name__ == '__main__':
    app.run_server(debug=True)
'''
    
    print(dash_code)
    
    print("""
    ADVANTAGES OF WEB APPROACH:
    • Smooth, responsive interactions
    • Works on any device with a browser
    • Easy to share with others
    • Professional-looking interface
    • Can integrate with databases, APIs, etc.
    """)

def run_drag_and_drop_editor():
    """
    Run the drag-and-drop spline editor.
    """
    print("=" * 80)
    print("INTERACTIVE B-SPLINE EDITOR")
    print("=" * 80)
    
    print("""
    Starting the drag-and-drop spline editor...
    
    HOW TO USE:
    1. Drag the red control points to see the spline change in real time
    2. Use the degree slider to change spline smoothness
    3. Click Reset to restore original points
    4. Close the window when done
    
    WHAT TO OBSERVE:
    • Local control: moving one point affects only nearby curve regions
    • Degree effects: higher degree = smoother curves
    • Control polygon: dashed red line shows control point connections
    """)
    
    # Create the interactive editor
    editor = InteractiveSplineEditor()
    plt.show()
    
    print("✓ Interactive editor closed")

def run_click_to_add_editor():
    """
    Run the click-to-add spline editor.
    """
    print("\n" + "=" * 60)
    print("CLICK-TO-ADD SPLINE EDITOR")
    print("=" * 60)
    
    print("""
    Starting the click-to-add spline editor...
    
    HOW TO USE:
    1. Left click anywhere to add a control point
    2. Right click near a point to remove it
    3. Need at least 4 points for a proper B-spline
    4. Close the window when done
    """)
    
    # Create the click-to-add editor
    editor = ClickToAddSplineEditor()
    plt.show()
    
    print("✓ Click-to-add editor closed")

if __name__ == "__main__":
    # Set up matplotlib for interactivity
    plt.ion()  # Turn on interactive mode
    
    print("=" * 80)
    print("INTERACTIVE B-SPLINE EDITORS")
    print("=" * 80)
    
    print("""
    This tutorial demonstrates several approaches to interactive spline editing:
    
    1. Drag-and-drop control points (matplotlib)
    2. Click-to-add/remove points (matplotlib)  
    3. Alternative approaches for better interactivity
    
    Each approach has trade-offs between ease of implementation and user experience.
    """)
    
    while True:
        print("\n" + "=" * 40)
        print("Choose an interactive demo:")
        print("1. Drag-and-drop editor")
        print("2. Click-to-add editor")
        print("3. Show alternative approaches")
        print("4. Exit")
        
        try:
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == '1':
                run_drag_and_drop_editor()
            elif choice == '2':
                run_click_to_add_editor()
            elif choice == '3':
                demonstrate_alternative_approaches()
                create_jupyter_widget_example()
                create_web_app_example()
            elif choice == '4':
                break
            else:
                print("Invalid choice. Please enter 1-4.")
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("\n" + "=" * 80)
    print("🎉 INTERACTIVE TUTORIAL COMPLETE!")
    print("=" * 80)
    print("""
    You've experienced hands-on spline manipulation!
    
    KEY TAKEAWAYS:
    • Control points provide intuitive curve control
    • Local control: moving one point affects only nearby regions
    • Higher degree = smoother curves (but more computation)
    • Interactive editing helps build intuition about spline behavior
    
    NEXT STEPS:
    • Try the Jupyter widgets approach for smoother interaction
    • Consider web-based tools for sharing with others
    • Experiment with different spline degrees and point configurations
    """)