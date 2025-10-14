import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D


class CartPole3D:
    """
    Simulates the dynamics of a 3D cart-pole (spherical pendulum on a movable base).

    The equations of motion are provided in the mass-matrix form (derived from the Lagrangian equations):
    M(q) * q_ddot = -h(q, q_dot) + d(q_dot) + u
    with mass matrix M, nonlinear terms h, minimal coordinates q, dissipative forces d and input forces u
    """

    def __init__(self, init_state, m_cart=5.0, m_pend=1.0, l_pend=1.0, d_cart=0.5, d_pend=0.01, dt=0.01):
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
        self.D = np.diag((d_cart, d_cart, d_pend, d_pend))  # damping matrix
        self.g = 9.81                                       # earth acceleration [m/s^2]

        # Precomputed constants
        self._m_M = self.M + self.m
        self._ml = self.m * self.l
        self._ml2 = self.m * self.l ** 2
        self._mlg = self.m * self.l * self.g

        # Initialize state variables (z = [q^T, q_dot^T] with q = [x, y, theta, phi])
        self.x = 0.
        self.y = 0.
        self.theta = 0.05
        self.phi = -1.2
        self.x_dot = 0.
        self.y_dot = 0.
        self.theta_dot = 0.
        self.phi_dot = 0.

        # Auxiliary variables for trigonometric expressions
        self._update_aux_vars()

        # Simulation parameters
        self.dt = dt

        # Store simulation
        self.history = []

    # ---------------- internal computations ----------------

    def _update_aux_vars(self):
        """
        Precompute all recurring trigonometric expressions
        :return:
        """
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
        h[2] = -self._ml2 * self._sTh_cTh * redExpr1 - self._mlg * self._sTh
        h[3] = 2 * self._ml2 * self._sTh_cTh * redExpr0

        return h

    def _compute_d_vector(self):
        """
        Private method computing the dissipative forces d(q_dot) as a result of viscous damping.
        :return: d(q_dot) as numpy array.
        """
        q_dot = np.array([self.x_dot, self.y_dot, self.theta_dot, self.phi_dot])
        return self.D @ q_dot

    def _compute_q_ddot(self, u=None):
        """
        Private method computing the second time derivative of q.
        :param u: control input (If None, then zero vector).
        :return:
        """
        M = self._compute_M_matrix()
        h = self._compute_h_vector()
        d = self._compute_d_vector()
        if u is None:
            u = np.zeros(4)

        # Compute the right-hand side of the linear matrix equation in mass matrix form
        rhs = -h + d + u

        # Solve the linear matrix equation M*q_ddot = rhs directly if possible otherwise by means of regularization or
        # least squares computation
        try:
            return np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            pass

        # condition-based path (near pole: sin^2(theta) ~ 0)
        if self._s2Th < 1e-10:      # ToDo: investigate threshold value
            M_regularized = M.copy()
            M_regularized[3, 3] += 1e-8 * self._ml2  # targeted, dimensionally consistent reg # ToDo: investigate substitute value
            try:
                return np.linalg.solve(M_regularized, rhs)
            except np.linalg.LinAlgError:
                pass

        # robust fallback by means of least-squares/pseudo-inverse approach
        return np.linalg.lstsq(M, rhs, rcond=1e-12)[0]      # ToDo: check what this line does (incl. rcond)

    # ---------------- integration ----------------

    def step(self, u=None):
        """
        Method simulating a single time step by means of the semi-implicit Euler method.
        :param u: control input (If None, then zero vector).
        :return:
        """
        q_ddot = self._compute_q_ddot(u)

        # Integrate (Euler method)
        self.x_dot += self.dt * q_ddot[0]
        self.y_dot += self.dt * q_ddot[1]
        self.theta_dot += self.dt * q_ddot[2]
        self.phi_dot += self.dt * q_ddot[3]

        self.x += self.dt * self.x_dot
        self.y += self.dt * self.y_dot
        self.theta += self.dt * self.theta_dot
        self.phi += self.dt * self.phi_dot

        # Update auxiliary variables
        self._update_aux_vars()

        # Save state for visualization
        self.history.append([self.x, self.y, self.theta, self.phi])
        return np.array([self.x, self.y, self.theta, self.phi])

    def simulate(self, T=10.0, u_fun=None):
        """
        Simulate for time T with optional control input u_fun.
        :param T:
        :param u_fun:
        :return:
        """
        n_steps = int(T / self.dt)
        self.history = []
        for k in range(n_steps):
            t = k * self.dt
            u = u_fun(t) if u_fun is not None else None
            self.step(u)
        self.history = np.array(self.history)
        return self.history

    # ToDo: Continue here (eine bewegte Simulation hinzufügen mit Steuerung über Tastatur!)
    # ---------------- visualization ----------------

    def visualize(self):
        """
        3D animation of the cart-pole motion.
        :return:
        """
        if self.history is None or len(self.history) == 0:
            raise RuntimeError("Run simulate() first.")

        X, Y, TH, PH = self.history.T
        L = self.l

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        # Draw static elements (axes)
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_zlim(0, 2)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title("3D Cart–Pendulum Simulation")

        # Plot trajectory of the pendulum tip
        tip_x = X + L * np.sin(TH) * np.cos(PH)
        tip_y = Y + L * np.sin(TH) * np.sin(PH)
        tip_z = L * np.cos(TH)

        ax.plot(X, Y, np.zeros_like(X), 'k--', alpha=0.5, label='Cart path')
        ax.plot(tip_x, tip_y, tip_z, 'r-', label='Pendulum tip trajectory')

        # Draw the final configuration
        ax.plot([X[-1], tip_x[-1]], [Y[-1], tip_y[-1]], [0, tip_z[-1]], 'b-', linewidth=3)
        ax.scatter(tip_x[-1], tip_y[-1], tip_z[-1], color='r', s=50)
        ax.legend()
        plt.show()

    # ---------- animation ----------
    def animate(self, speed=1.0, cart_size=0.2):
        """
        3D animation with visible cart.
        :param speed:
        :param cart_size:
        :return:
        """
        if len(self.history) == 0:
            raise RuntimeError("Run simulate() first.")

        X, Y, TH, PH = self.history.T
        L = self.l
        tip_x = X + L * np.sin(TH) * np.cos(PH)
        tip_y = Y + L * np.sin(TH) * np.sin(PH)
        tip_z = L * np.cos(TH)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_zlim(0, 2)
        ax.set_xlabel('X');
        ax.set_ylabel('Y');
        ax.set_zlabel('Z')
        ax.set_title("3D Cart–Pendulum Simulation with Cart")

        # Pendulum rod & tip
        pend_line, = ax.plot([], [], [], 'r-', lw=2)
        tip_point, = ax.plot([], [], [], 'ro', markersize=6)
        # Cart box (drawn as a cube)
        cart_box = [ax.plot([], [], [], 'k-', lw=2)[0] for _ in range(12)]

        # Ground path
        path_line, = ax.plot([], [], [], 'k--', alpha=0.4)

        # Cube edges relative to cart center
        cs = cart_size / 2
        cube_edges = [
            [[-cs, -cs, 0], [cs, -cs, 0]],
            [[cs, -cs, 0], [cs, cs, 0]],
            [[cs, cs, 0], [-cs, cs, 0]],
            [[-cs, cs, 0], [-cs, -cs, 0]],
            [[-cs, -cs, 0], [-cs, -cs, cs]],
            [[cs, -cs, 0], [cs, -cs, cs]],
            [[cs, cs, 0], [cs, cs, cs]],
            [[-cs, cs, 0], [-cs, cs, cs]],
            [[-cs, -cs, cs], [cs, -cs, cs]],
            [[cs, -cs, cs], [cs, cs, cs]],
            [[cs, cs, cs], [-cs, cs, cs]],
            [[-cs, cs, cs], [-cs, -cs, cs]],
        ]

        def init():
            for line in cart_box:
                line.set_data([], [])
                line.set_3d_properties([])
            pend_line.set_data([], [])
            pend_line.set_3d_properties([])
            tip_point.set_data([], [])
            tip_point.set_3d_properties([])
            path_line.set_data([], [])
            path_line.set_3d_properties([])
            return cart_box + [pend_line, tip_point, path_line]

        def update(i):
            # Cart position
            cx, cy = X[i], Y[i]
            cz = 0

            # Update cube (cart)
            for line, e in zip(cart_box, cube_edges):
                p1 = np.array(e[0]) + np.array([cx, cy, cz])
                p2 = np.array(e[1]) + np.array([cx, cy, cz])
                line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
                line.set_3d_properties([p1[2], p2[2]])

            # Update pendulum
            pend_line.set_data([cx, tip_x[i]], [cy, tip_y[i]])
            pend_line.set_3d_properties([cz, tip_z[i]])

            tip_point.set_data([tip_x[i]], [tip_y[i]])
            tip_point.set_3d_properties([tip_z[i]])

            # Ground path
            path_line.set_data(X[:i], Y[:i])
            path_line.set_3d_properties(np.zeros(i))

            return cart_box + [pend_line, tip_point, path_line]

        ani = FuncAnimation(fig, update, frames=len(X),
                            init_func=init, interval=self.dt * 1000 / speed,
                            blit=True)
        # ani.save("cartpole3d.mp4", fps=30)

        plt.show()
        return ani

# ---------------- example usage ----------------
if __name__ == "__main__":

    # Define initial system state
    init_state = [0.,           # x position
                  0.,           # y position
                  0.01,         # theta angle
                  -1.57,        # phi angle
                  0.,           # x_dot velocity
                  0.,           # y_dot velocity
                  0.,           # theta_dot velocity
                  0.]           # phi_dot velocity

    # Create model
    sim = CartPole3D(init_state, m_cart=5.0, m_pend=1.0, l_pend=1.0, d_cart=0.01, d_pend=0.01, dt=0.01)

    # Define simple control: small push in x for 1 s
    def u_fun(t):
        Fx = 5.0 if t < 1.0 else 0.0
        Fy = 0.0
        tau_th = 0.0
        tau_ph = 0.0
        return np.array([Fx, Fy, tau_th, tau_ph])

    # res = sim.simulate(T=10.0, u_fun=u_fun)
    res = sim.simulate(T=10.0)
    # sim.visualize()
    #print(res.shape)
    sim.animate(speed=1.)