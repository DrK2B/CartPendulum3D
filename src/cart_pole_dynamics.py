import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class CartPole3D:
    """
    Simulates the system dynamics of a 3D cart-pole system.

    The equations of motion are provided in the mass-matrix form (derived from the Lagrangian equations):
    M(q) * q_ddot = -h(q, q_dot) +d(q_dot) +u
    with mass matrix M, nonlinear terms h, minimal coordinates q, dissipative forces d and input forces u
    """

    def __init__(self, m_cart=5.0, m_pend=1.0, l_pend=1.0, d_cart=0., d_pend=0.):
        """
        Initialises the simulation model with system parameters.

        :param m_cart: Mass of the cart [kg].
        :param m_pend: Mass of the pendulum [kg].
        :param l_pend: Length of the pendulum rod [m].
        :param d_cart: Viscous damping for cart movement in x and y direction  [N·s/m].
        :param d_pend: Viscous damping for pendulum movement in theta and phi direction  [N·m·s/rad].
        """
        # Constants
        self.M = m_cart
        self.m = m_pend
        self.l = l_pend
        self.D = np.diag((d_cart, d_cart, d_pend, d_pend))
        self.g = 9.81                                       # earth acceleration [m/s^2]

        self._m_M = self.M + self.m
        self._ml = self.m * self.l
        self._ml2 = self.m * self.l ** 2
        self._mlg = self.m * self.l * self.g

        # Variables z = [q^T, q_dot^T] with q = [x, y, theta, phi]
        self.x = 0.
        self.y = 0.
        self.theta = 0.01
        self.phi = 0.
        self.x_dot = 0.
        self.y_dot = 0.
        self.theta_dot = 0.
        self.phi_dot = 0.

        # Auxiliary variables for trigonometric expressions
        self._cTh = np.cos(self.theta)
        self._sTh = np.sin(self.theta)
        self._cPh = np.cos(self.phi)
        self._sPh = np.sin(self.phi)
        self._sTh_cTh = self._sTh * self._cTh
        self._cTh_cPh = self._cTh * self._cPh
        self._sTh_cPh = self._sTh * self._cPh
        self._sTh_sPh = self._sTh * self._sPh
        self._cTh_sPh = self._cTh * self._sPh
        self._s2Th = self._sTh ** 2

        # Attributes to store the simulation results
        self.solution = None
        self.results = None

    def _update_aux_vars(self):
        self._cTh = np.cos(self.theta)
        self._sTh = np.sin(self.theta)
        self._cPh = np.cos(self.phi)
        self._sPh = np.sin(self.phi)
        self._sTh_cTh = self._sTh * self._cTh
        self._cTh_cPh = self._cTh * self._cPh
        self._sTh_cPh = self._sTh * self._cPh
        self._sTh_sPh = self._sTh * self._sPh
        self._cTh_sPh = self._cTh * self._sPh
        self._s2Th = self._sTh ** 2
        return

    def _compute_M_matrix(self):
        """
        Private method computing the mass matrix M(q).
        :return: M(q) as numpy array.
        """
        # compute redundant expressions
        redExpr20 = self._ml * self._cTh_cPh
        redExpr30 = -self._ml * self._sTh_sPh
        redExpr21 = self._ml * self._cTh_sPh
        redExpr31 = self._ml * self._sTh_cPh
        return np.array([[self._m_M, 0., redExpr20, redExpr30],
                         [0., self._m_M, redExpr21, redExpr31],
                         [redExpr20, redExpr21, self._ml2, 0.],
                         [redExpr30, redExpr31, 0., self._ml2 * self._s2Th]])

    def _compute_h_vector(self):
        """
        Private method computing the nonlinear and gravitational terms h(q, q_dot).
        :return: h(q, q_dot) as numpy array.
        """
        # compute redundant expressions
        redExpr0 = self.theta_dot * self.phi_dot
        redExpr1 = self.phi_dot ** 2
        redExpr2 = redExpr1 + self.theta_dot ** 2

        h = np.zeros(4)
        h[0] = self._ml * (-self._sTh_cPh * redExpr2 - 2 * self._cTh_sPh * redExpr0)
        h[1] = self._ml * (-self._sTh_sPh * redExpr2 + 2 * self._cTh_cPh * redExpr0)
        h[2] = -self._ml2 * self._sTh_cTh * redExpr1 + self._mlg * self._sTh
        h[3] = 2 * self._ml2 * self._sTh_cTh * redExpr0

        return h

    def _compute_d_vector(self):
        """
        Private method computing the dissipative forces d(q_dot) as a result of viscous damping.
        :return: d(q_dot) as numpy array.
        """
        q_dot = np.array([self.x_dot, self.y_dot, self.theta_dot, self.phi_dot])
        return self.D @ q_dot

    def zero_control_input(self):
        """
        Method which outputs no zero control input.
        This function serves as a placeholder for the controller.
        :return: numpy array (zero vector).
        """
        return np.zeros(4)

    def _compute_rhs(self):
        """
        Private method computing the right hand side (rhs) forces -h(q, q_dot)+d(q_dot)+u.
        :return: rhs as numpy array.
        """
        h = self._compute_h_vector()
        d = self._compute_d_vector()
        u = self.zero_control_input()

        return -h +d +u

    def _compute_q_ddot(self):
        """
        Private method computing the second time derivative of q.
        :return:
        """
        M = self._compute_M_matrix()
        rhs = self._compute_rhs()

        # Solve the linear matrix equation M*q_ddot = rhs
        return np.linalg.solve(M, rhs)

    # ToDo: continue here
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
