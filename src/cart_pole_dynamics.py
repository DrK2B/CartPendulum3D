import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D


class CartPole3D:
    """
    Simulates the dynamics of a 3D cart-pole (spherical pendulum on a movable base).

    The equations of motion are provided in the mass-matrix form (derived from the Lagrangian equations):
    M(q) * q_ddot = -h(q, q_dot) + d(q_dot) + u
    with mass matrix M, nonlinear terms h, minimal coordinates q, dissipative forces d and input forces u.
    The minimal coordinates are defined as q = [x, y, theta, phi].
    """

    def __init__(self, init_state, m_cart=5.0, m_pend=1.0, l_pend=1.0, d_cart=0.1, d_pend=0.05, dt=0.01):
        """
        Initialises the simulation model with system parameters.

        :param init_state: Initial system state [x0, y0, theta0, phi0, xdot0, ydot0, thetadot0, phidot0].
        :param m_cart: Mass of the cart [kg].
        :param m_pend: Mass of the pendulum [kg].
        :param l_pend: Length of the pendulum rod [m].
        :param d_cart: Viscous damping for cart movement in x and y direction  [N·s/m].
        :param d_pend: Viscous damping for pendulum movement in theta and phi direction  [N·m·s/rad].
        """
        # Constants
        self.M_c = m_cart
        self.M_p = m_pend
        self.L = l_pend
        self.D = np.diag((d_cart, d_cart, d_pend, d_pend))  # damping matrix
        self.G = 9.81                                       # earth acceleration [m/s^2]

        # Precomputed constants
        self._M = self.M_c + self.M_p
        self._MpL = self.M_p * self.L
        self._MpL2 = self.M_p * self.L ** 2
        self._MpLG = self.M_p * self.L * self.G

        # Initialize state variables (z = [q^T, q_dot^T] with q = [x, y, theta, phi])
        self.x = init_state[0]
        self.y = init_state[1]
        self.theta = init_state[2]
        self.phi = init_state[3]
        self.x_dot = init_state[4]
        self.y_dot = init_state[5]
        self.theta_dot = init_state[6]
        self.phi_dot = init_state[7]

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

    def _compute_mass_matrix(self):
        """
        Private method computing the mass matrix M(q).
        :return: M(q) as numpy array.
        """
        # compute redundant expressions
        red_expr_20 = self._MpL * self._cTh_cPh
        red_expr_30 = -self._MpL * self._sTh_sPh
        red_expr_21 = self._MpL * self._cTh_sPh
        red_expr_31 = self._MpL * self._sTh_cPh

        return np.array([[self._M, 0., red_expr_20, red_expr_30],
                         [0., self._M, red_expr_21, red_expr_31],
                         [red_expr_20, red_expr_21, self._MpL2, 0.],
                         [red_expr_30, red_expr_31, 0., self._MpL2 * self._s2Th]])

    def _compute_h_vector(self):
        """
        Private method computing the nonlinear and gravitational terms h(q, q_dot).
        :return: h(q, q_dot) as numpy array.
        """
        # compute redundant expressions
        red_expr_0 = self.theta_dot * self.phi_dot
        red_expr_1 = self.phi_dot ** 2
        red_expr_2 = red_expr_1 + self.theta_dot ** 2

        h = np.zeros(4)
        h[0] = self._MpL * (-self._sTh_cPh * red_expr_2 - 2 * self._cTh_sPh * red_expr_0)
        h[1] = self._MpL * (-self._sTh_sPh * red_expr_2 + 2 * self._cTh_cPh * red_expr_0)
        h[2] = -self._MpL2 * self._sTh_cTh * red_expr_1 - self._MpLG * self._sTh
        h[3] = 2 * self._MpL2 * self._sTh_cTh * red_expr_0

        return h

    def _compute_d_vector(self):
        """
        Private method computing the dissipative forces d(q_dot) as a result of viscous damping.
        :return: d(q_dot) as numpy array.
        """
        q_dot = np.array([self.x_dot, self.y_dot, self.theta_dot, self.phi_dot])
        return self.D @ q_dot

    def _compute_q_ddot(self, u=None, gl_threshold=1e-6, reg_strength=1e-5):
        """
        Private method computing the second time derivative of q.
        :param u: control input (If None, then zero vector).
        :param gl_threshold: numerical threshold to detect gimbal lock (sin(theta)≈0).
        :param reg_strength: Scaling factor defining the magnitude of the regularization in case of gimbal lock.
        :return:
        """
        M = self._compute_mass_matrix()
        h = self._compute_h_vector()
        d = self._compute_d_vector()
        if u is None:
            u = np.zeros(4)

        # Compute the right-hand side of the linear matrix equation in mass matrix form
        rhs = -h + d + u

        # Check for impending gimbal lock
        if self._s2Th < gl_threshold:
            M = M.copy()
            # Add small regularization to avoid singular mass matrix
            M[3, 3] += reg_strength * self._MpL2

        # Try to solve the linear matrix equation M*q_ddot = rhs directly if possible...
        try:
            return np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            # ...otherwise solve corresponding least-squares problem for q_ddot
            print("Least squares was used to compute q_ddot!")
            return np.linalg.lstsq(M, rhs, rcond=1e-12)[0]

    def _dynamics(self, z, u):
        """
        Computes the time derivative z_dot = f(z, u) for the given full system state z = [q, q_dot].
        :param z: full state vector
        :param u: control input vector
        :return: z_dot = f(z, u)
        """
        x, y, theta, phi, x_dot, y_dot, theta_dot, phi_dot = z

        # Assign temporary state for internal computations
        self.x, self.y, self.theta, self.phi = x, y, theta, phi
        self.x_dot, self.y_dot, self.theta_dot, self.phi_dot = x_dot, y_dot, theta_dot, phi_dot

        # Update auxiliary variables for current state
        self._update_aux_vars()

        # Compute accelerations q_ddot
        q_ddot = self._compute_q_ddot(u)

        # Return z_dot
        return np.array([x_dot, y_dot, theta_dot, phi_dot,
                         q_ddot[0], q_ddot[1], q_ddot[2], q_ddot[3]])

    # ---------------- integration ----------------

    def step_euler_si(self, u=None):
        """
        Method simulating a single time step by means of the semi-implicit Euler method.
        (Is not reliable since Euler method can lead to unstable simulation results!)
        :param u: control input (If None, then zero vector).
        :return: updated minimal coordinates q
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

        # Save state
        self.history.append([self.x, self.y, self.theta, self.phi])
        return np.array([self.x, self.y, self.theta, self.phi])

    def step(self, u=None, method="RK4"):
        """
        Performs a single time step simulation by means of the RK4 method.
        (Provides higher accuracy and better stability than the Euler method.)
        :param u: external control input (If None, then zero vector).
        :param method: integration method to use (default: "RK4", alternative: "Euler")
        :return: updated minimal coordinates q
        """

        # Construct current state vector
        z = np.array([self.x, self.y, self.theta, self.phi,
                      self.x_dot, self.y_dot, self.theta_dot, self.phi_dot])

        if method == "RK4":
            # Runge–Kutta 4 integration
            k1 = self._dynamics(z, u)
            k2 = self._dynamics(z + 0.5 * self.dt * k1, u)
            k3 = self._dynamics(z + 0.5 * self.dt * k2, u)
            k4 = self._dynamics(z + self.dt * k3, u)

            z_new = z + (self.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        elif method == "Euler":
            # Euler integration
            z_new = z + self.dt * self._dynamics(z, u)

        else:
            raise NotImplementedError("Method '{}' not recognized!".format(method))

        # Update internal state
        self.x, self.y, self.theta, self.phi, self.x_dot, self.y_dot, self.theta_dot, self.phi_dot = z_new

        # Update auxiliary variables
        self._update_aux_vars()

        # Save state
        self.history.append([self.x, self.y, self.theta, self.phi])
        return np.array([self.x, self.y, self.theta, self.phi])

    def simulate(self, T=10.0, u_fun=None):
        """
        Simulate for time T with optional control input u_fun.
        :param T: total simulation time
        :param u_fun: control function
        :return: trajectory of minimal coordinates q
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
        L = self.L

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
        L = self.L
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
    initial_state = [0.,           # x position
                  0.,           # y position
                  np.pi-0.1,         # theta angle
                  -1.57,        # phi angle
                  0.,           # x_dot velocity
                  0.,           # y_dot velocity
                  0.,           # theta_dot velocity
                  0.]           # phi_dot velocity

    # Create model
    sim = CartPole3D(initial_state, dt=0.01)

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
    sim.animate(speed=10.)