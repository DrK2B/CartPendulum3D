import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class CartPole3D:
    """
    Simulates the system dynamics of a 3D cart-pole system.

    The equations of motion are provided in the mass-matrix form:
    M(q) * q_ddot = -h(q, q_dot) +d(q_dot) +u
    with mass matrix M, nonlinear terms h, minimal coordinates q, dissipative forces d and input forces u
    """

    def __init__(self, m_cart=5.0, m_pend=1.0, l_pend=1.0):
        """
        Initialises the simulation model with system parameters.

        :param m_cart: Mass of the cart [kg].
        :param m_pend: Mass of the pendulum [kg].
        :param l_pend: Length of the pendulum rod [m].
        """
        self.m_cart = m_cart
        self.m_pend = m_pend
        self.l_pend = l_pend

        # Attributes to store the simulation results
        self.solution = None
        self.results = None

    def _dynamics(self, t, z):
        """
        Private method defining the system dynamics (1st order ODEs).

        :param t: Current time (passed by the solver).
        :param z: Current state vector [x, y, theta, phi, x_dot, y_dot, theta_dot, phi_dot].
        :return: The derivative of the state vector dz/dt.
        """
        # Unpack the state vector into generalized coordinates and velocities
        q = z[:4]       # Positions [x, y, theta, phi]
        q_dot = z[4:]   # Velocities [x_dot, y_dot, theta_dot, phi_dot]

        # ToDo: Compute M, h and d here
        M = np.zeros((4, 4))
        h = np.zeros(4)
        d = np.zeros(4)
        u = np.zeros(4)

        # Compute the right-hand side of mass-matrix form
        rhs = -h +d +u

        # Efficiently solve the linear system M * q_ddot = RHS for q_ddot
        try:
            q_ddot = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            # Catches the case where M becomes singular (a numerical issue)
            print(f"Warning: Mass matrix is singular at t={t:.2f}. Setting acceleration to zero.")
            q_ddot = np.zeros(4)
