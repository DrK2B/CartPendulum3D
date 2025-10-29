# 3D Cart-Pendulum Simulator

This project provides a Python-based simulation of a 3D cart-pendulum system, also known as a spherical inverted pendulum on a movable cart. It features a detailed physics model, multiple numerical integration methods, and rich visualizations including 3D animations and state/energy plots.

The dynamics are derived from Lagrangian mechanics, resulting in a set of ordinary differential equations in mass-matrix form. The simulator can solve these equations to predict the system's behavior over time under various initial conditions and control inputs.



## Features

*   **3D Physics Model**: Accurately models the non-linear dynamics of a spherical pendulum on a cart.
*   **Numerical Solvers**: Includes multiple integration methods:
    *   Explicit Euler
    *   Runge-Kutta 4 (RK4)
    *   Semi-Implicit Euler & RK4
    *   Implicit Euler (using Newton-Raphson for stability)
*   **Comprehensive Visualization**:
    *   A detailed 3D animation of the system.
    *   2D projections of the motion onto the XY, YZ, and XZ planes.
    *   Plots for all 8 system states over time.
    *   Plots for kinetic, potential, and total mechanical energy to verify physical correctness.
*   **Extensible**: Designed to easily incorporate custom control laws.

## Installation

To set up the project, you'll need Python 3.8+ and a few common scientific computing packages.

1.  **Clone the repository:**
    ```sh
    git clone https://github.com/DrK2B/InvertedPendulum.git
    cd InvertedPendulum
    ```

2.  **Create a virtual conda environment (recommended):**
    ```sh
    conda create -n inverted_pendulum python=3.9
    conda activate inverted_pendulum
    ```

3.  **Install the required packages:**
    The project requires `numpy` and `matplotlib`. You can install them using pip:
    ```sh
    pip install numpy matplotlib
    ```

    **Optional: For Saving Animations**

    To save animations as MP4 files (using the `save=True` option in the `animate` function), you also need to have **ffmpeg** installed on your system.

    *   **If using Conda (recommended):** You can install it directly into your environment:
        ```sh
        conda install -c conda-forge ffmpeg
        ```
    *   **Otherwise:** You will need to download it from the official ffmpeg website and ensure its location is added to your system's PATH environment variable.

## How to Use the Simulator

All the core logic is contained within `src/cart_pendulum_dynamics.py`. You can run the script directly to see a default simulation.

```sh
python src/cart_pendulum_dynamics.py
```

This will execute the example code in the `if __name__ == "__main__"` block, which simulates the system and displays the energy plot followed by the animation window.

### Customizing the Simulation

You can easily customize the simulation by modifying the main execution block at the bottom of `src/cart_pendulum_dynamics.py`.

#### 1. Changing the Initial State

The initial state `z0` is an 8-element NumPy array representing the system's position and velocity.

```python
# z0 = [x, y, theta, phi, x_dot, y_dot, theta_dot, phi_dot]
z0 = [0.,       # Initial x position [m]
      0.,       # Initial y position [m]
      0.1,      # Initial theta angle [rad] (polar angle from Z-axis)
      np.pi/2., # Initial phi angle [rad] (azimuthal angle in XY-plane)
      0.,       # Initial x velocity [m/s]
      0.,       # Initial y velocity [m/s]
      0.,       # Initial theta angular velocity [rad/s]
      0.]       # Initial phi angular velocity [rad/s]

model = CartPendulum3D(z0)
```

#### 2. Adjusting Model and Simulator Parameters

You can change physical parameters (mass, length) when creating the `CartPendulum3D` object and simulation parameters (time step, duration) when creating the `Simulator` object.

```python
# Create a model with a heavier pendulum
model = CartPendulum3D(z0, m_pend=2.0, l_pend=1.5)

# Create a simulator for a shorter duration with a smaller time step
sim = Simulator(model, dt=0.001, t_sim=5.0)
```

#### 3. Choosing an Integration Method

Pass the `method` argument to `sim.simulate()`. The `ImplEuler` method is generally the most stable for this stiff system.

```python
# Available methods: "Euler", "RK4", "Euler-SI", "RK4-SI", "ImplEuler"
sim.simulate(method="ImplEuler")
```

#### 4. Applying a Control Input

To apply external forces or torques, define a controller function that takes time `t` as an input and returns a 4-element NumPy array `[Fx, Fy, tau_th, tau_ph]`. Pass this function to `sim.simulate()` using the `u_fun` argument.

A `dummy_controller` is provided as an example:

```python
def dummy_controller(t, y=None):
    """Exerts a small push in x direction for 1 s."""
    Fx = -5.0 if t < 1.0 else 0.0
    Fy = 0.0
    tau_th = 0.0
    tau_ph = 0.0
    return np.array([Fx, Fy, tau_th, tau_ph])

# Run the simulation with the controller
sim.simulate(u_fun=dummy_controller, method="ImplEuler")
```

### Viewing Results

The `Simulator` class provides methods to visualize the results after a simulation has been run.

*   **`sim.animate(speed=10)`**: Shows the main 3D animation and 2D projections. The `speed` argument sets the *target* playback speed relative to the simulation's real-time.
    *   `speed=1`: Aims for real-time playback.
    *   `speed > 1`: Aims for faster-than-real-time playback (e.g., `speed=10` is 10x faster).
    *   `speed < 1`: Aims for slow-motion playback (e.g., `speed=0.5` is half-speed).
    
    **Note**: The actual playback speed is limited by your computer's performance. If the time to compute and render a single frame is longer than the target interval (`dt / speed`), the animation will run slower than intended.
*   **`sim.plot_energy()`**: Plots the kinetic, potential, and total mechanical energy over time. This is useful for verifying that the simulation is physically plausible (i.e., energy is conserved or dissipated correctly).
*   **`sim.plot_states()`**: Generates 8 subplots showing the time evolution of each state variable.

## Running Tests

The project includes a suite of unit tests to verify the correctness of the physics calculations and simulator logic. To run the tests, navigate to the project's root directory (`InvertedPendulum`) and run:

```sh
python -m unittest discover
```

You should see an "OK" message indicating that all tests passed successfully.