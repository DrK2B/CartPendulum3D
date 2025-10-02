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

    def __init__(self, m_cart=5.0, m_pend=1.0, l_pend=1.0, d_cart=0., d_pend=0.):
        """
        Initialises the simulation model with system parameters.

        :param m_cart: Mass of the cart [kg].
        :param m_pend: Mass of the pendulum [kg].
        :param l_pend: Length of the pendulum rod [m].
        :param d_cart: Damping coefficients for cart movement in x and y direction  [Ns/m].
        :param d_pend: Damping coefficients for pendulum movement in theta and phi direction  [Nms].
        """
        # Constants
        self.M = m_cart
        self.m = m_pend
        self.l = l_pend
        self.D = np.diag((d_cart, d_cart, d_pend, d_pend))
        self.g = 9.81               # earth acceleration

        self.m_M = self.M + self.m
        self.ml = self.m * self.l
        self.ml2 = self.m * self.l**2
        self.mlg = self.m * self.l * self.g

        # Variables
        self.x = 0.
        self.y = 0.
        self.theta = 0.01
        self.phi = 0.0

        # Auxiliary variables
        self._cos_theta = np.cos(self.theta)
        self._sin_theta = np.sin(self.theta)
        self._cos_phi = np.cos(self.phi)
        self._sin_phi = np.sin(self.phi)
        self._cTheta_cPhi = self._cos_theta * self._cos_phi
        self._sTheta_cPhi = self._sin_theta * self._cos_phi
        self._sTheta_sPhi = self._sin_theta * self._sin_phi
        self._cTheta_sPhi = self._cos_theta * self._sin_phi
        self.s2Theta = self._sin_theta**2

        # Attributes to store the simulation results
        self.solution = None
        self.results = None

    def _update_aux_vars(self):
        self._cos_theta = np.cos(self.theta)
        self._sin_theta = np.sin(self.theta)
        self._cos_phi = np.cos(self.phi)
        self._sin_phi = np.sin(self.phi)
        self._cTheta_cPhi = self._cos_theta * self._cos_phi
        self._sTheta_cPhi = self._sin_theta * self._cos_phi
        self._sTheta_sPhi = self._sin_theta * self._sin_phi
        self._cTheta_sPhi = self._cos_theta * self._sin_phi
        self.s2Theta = self._sin_theta**2
        return

    def _compute_mass_matrix(self):
        """
        Private method computing the mass matrix for current pendulum angles.
        :return: Mass matrix as numpy array.
        """
        mass_matrix = np.array([[self.m_M, 0., self.ml*self._cTheta_cPhi, -self.ml*self._sTheta_sPhi],
                                [0., self.m_M, self.ml*self._cTheta_sPhi, self.ml*self._sTheta_cPhi],
                                [self.ml*self._cTheta_cPhi, self.ml*self._cTheta_sPhi, self.ml2, 0.],
                                [-self.ml*self._sTheta_sPhi, self.ml*self._sTheta_cPhi, 0., self.ml2*self.s2Theta]])

        return mass_matrix

    # ToDo: finish this and continue with dynamics function (exploit redundant expressions such as phi_dot_squared!)
    def _compute_nonlinearities(self):
        """
        Private method computing the nonlinear terms for current pendulum angles.
        :return: Nonlinearities as numpy array.
        """


        nonlinear = np.array([[],
                              [],
                              [],
                              []])

        return nonlinear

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
        M = self._compute_mass_matrix(q(2), q(3))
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

        self._update_aux_vars()

        return
