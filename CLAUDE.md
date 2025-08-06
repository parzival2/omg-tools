# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OMG-tools (Optimal Motion Generation-tools) is a Python software toolbox for modeling, simulation and embedding of spline-based motion planning problems. It focuses on receding horizon control for single-agent systems and distributed control for multi-agent systems.

## Development Commands

### Installation and Setup
- Install in development mode: `python3 setup.py develop` or `pip install -e .`
- Install dependencies: Dependencies are managed through setup.py (casadi, matplotlib2tikz, six)

### Testing
- Run tests: `python3 setup.py test` (uses nose test runner)
- Test examples: `python3 -m pytest tests/test_examples.py` 
- Tests automatically run all Python example files in the examples/ directory (excluding GUI examples)

### Building and Distribution
- Build package: `python3 setup.py build`
- Create source distribution: `python3 setup.py sdist`
- Create wheel: `python3 setup.py bdist_wheel`

## Architecture

### Core Structure
The codebase is organized into several main modules:

- **vehicles/**: Vehicle models (Holonomic, Dubins, Quadrotor, AGV, Bicycle, Trailer, etc.)
- **problems/**: Problem formulations (Point2point, Formation, RendezVous, GCode problems)
- **environment/**: Environment and obstacle definitions
- **basics/**: Core mathematical components (geometry, splines, shapes)
- **execution/**: Simulation and visualization (Simulator, Deployer, plotting)
- **export/**: C++ code generation for real-time deployment
- **gui/**: Graphical interface components and G-code handling

### Key Concepts

#### OptiLayer Architecture
The framework uses an OptiLayer system with two main classes:
- **OptiFather**: Assembles the complete optimization problem 
- **OptiChild**: Base class for Vehicle, Problem, Environment, Obstacle classes

#### Problem Types
- **Point2point**: Basic trajectory planning between start and goal
- **Formation**: Multi-vehicle formation control
- **RendezVous**: Multi-vehicle meeting problems
- **GCodeProblem**: CNC machining trajectory generation
- **SchedulerProblem**: Multi-agent scheduling with collision avoidance

#### Vehicle Models
All vehicles inherit from a base Vehicle class and support:
- Spline-based trajectory representation
- Input/state constraints
- Safety distance collision avoidance
- Various kinematic models (holonomic, dubins, bicycle, quadrotor)

### Dependencies
- **CasADi**: Core optimization and automatic differentiation engine
- **matplotlib**: Plotting and visualization
- **numpy/scipy**: Numerical computations
- **imagemagick**: Required for GIF movie generation
- **HSL solvers**: Recommended for faster optimization (ma57)

### Example Usage Pattern
Typical workflow involves:
1. Create vehicle with initial/terminal conditions and constraints
2. Define environment with room boundaries and obstacles  
3. Set up problem (Point2point, Formation, etc.)
4. Initialize problem to build optimization structure
5. Create simulator and run motion planning
6. Visualize results and export movies/plots

The examples/ directory contains comprehensive usage examples for all major features.