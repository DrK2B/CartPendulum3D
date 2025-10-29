import numpy as np

import src.cart_pendulum_dynamics as cp
import src.controller as ctrl


def main():
    # Define initial system state
    z0 = [0.,           # x position
          0.,           # y position
          0.1,          # theta angle
          np.pi/2.,   # phi angle
          0.,           # x_dot velocity
          0.,           # y_dot velocity
          0.,           # theta_dot velocity
          0.]           # phi_dot velocity

    # Create model and simulator
    model = cp.CartPendulum3D(z0)
    sim = cp.Simulator(model, dt=0.005, t_sim=10.0)

    # Simulate system dynamics of the cart-pendulum model
    sim.simulate(u_fun=ctrl.dummy_controller, method="ImplEuler")
    # sim.simulate(method="ImplEuler")

    # Visual check of energy conservation / dissipation
    sim.plot_energy()

    # Animate system dynamics
    sim.animate(speed=100, save=False)

    # Plot state trajectory
    # sim.plot_states()

if __name__ == "__main__":
    main()