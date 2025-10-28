from pickle import UNICODE

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.ticker as ticker
import os
import datetime as dt


class CartPendulum3D:
    """
    Models the system dynamics of a 3D cart-pendulum (spherical pendulum on a movable base).

    The equations of motion are provided in the mass-matrix form (derived from the Lagrangian equations):
    M(q) * q_ddot = h(q, q_dot) + (- d(q_dot) + u) / (m_p * L)
    with mass matrix M, nonlinear terms h, minimal coordinates q, dissipative forces d and input forces u.
    The minimal coordinates are defined as q^T = [x, y, theta, phi].
    """

    def __init__(self, init_state, m_cart=5.0, m_pend=1.0, l_pend=1.0, d_cart=0.0, d_pend=0.0):
        """
        Initialises the simulation model with system parameters.

        :param init_state: Initial system state z0^T = [x0, y0, theta0, phi0, xdot0, ydot0, thetadot0, phidot0].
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
        self._M_invMpL = self._M / self._MpL

        # Initialize state variables (z^T = [q^T, q_dot^T] with q^T = [x, y, theta, phi])
        self.set_state(init_state)

    def set_state(self, z):
        """
        Sets the system state and updates the auxiliary variables accordingly.

        :param z: full state vector

        :return:
        """
        self.x, self.y, self.theta, self.phi, self.x_dot, self.y_dot, self.theta_dot, self.phi_dot = z
        self._update_aux_vars()

    def get_state(self):
        """
        Returns the system state z

        :return: numpy array containing the system state
        """
        return np.array([self.x, self.y, self.theta, self.phi,
                      self.x_dot, self.y_dot, self.theta_dot, self.phi_dot])

    def _update_aux_vars(self):
        """
        Precompute all recurring trigonometric expressions

        :return: /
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
        red_expr = -self._sTh_sPh

        return np.array([[self._M_invMpL, 0., self._cTh_cPh, red_expr],
                         [0., self._M_invMpL, self._cTh_sPh, self._sTh_cPh],
                         [self._cTh_cPh, self._cTh_sPh, self.L, 0.],
                         [red_expr, self._sTh_cPh, 0., self.L * self._s2Th]])

    def _compute_h_vector(self):
        """
        Private method computing the nonlinear and gravitational terms h(q, q_dot).

        :return: h(q, q_dot) as numpy array.
        """
        # compute redundant expressions
        # if not np.isnan(self.theta_dot):
        #     print("theta_dot = {}".format(self.theta_dot))
        # if not np.isnan(self.phi_dot):
        #     print("phi_dot = {}".format(self.phi_dot))
        red_expr_0 = self.theta_dot * self.phi_dot
        red_expr_1 = self.phi_dot ** 2
        red_expr_2 = red_expr_1 + self.theta_dot ** 2

        return np.array([self._sTh_cPh * red_expr_2 + 2. * self._cTh_sPh * red_expr_0,
                         self._sTh_sPh * red_expr_2 - 2. * self._cTh_cPh * red_expr_0,
                         self.L * self._sTh_cTh * red_expr_1 + self.G * self._sTh,
                         -2. * self.L * self._sTh_cTh * red_expr_0])

    def _compute_d_vector(self):
        """
        Private method computing the dissipative forces d(q_dot) as a result of viscous damping.

        :return: d(q_dot) as numpy array.
        """
        q_dot = np.array([self.x_dot, self.y_dot, self.theta_dot, self.phi_dot])
        return self.D @ q_dot

    def _compute_q_ddot(self, u=None, gl_threshold=1e-10, reg_strength=1e-9):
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
        rhs = h + (-d + u) / self._MpL

        # Check for impending gimbal lock
        if self._s2Th < gl_threshold:
            # Add small regularization to avoid singular mass matrix
            M[3, 3] += reg_strength * self.L

        # Try to solve the linear matrix equation M*q_ddot = rhs directly if possible...
        try:
            return np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            # ...otherwise solve corresponding least-squares problem for q_ddot
            print("Least squares was used to compute q_ddot!")
            return np.linalg.lstsq(M, rhs, rcond=1e-12)[0]

    def dynamics(self, z, u):
        """
        Computes the time derivative z_dot = f(z, u) for the given full system state z^T = [q^T, q_dot^T].

        :param z: full state vector
        :param u: control input vector

        :return: z_dot = f(z, u)
        """
        x, y, theta, phi, x_dot, y_dot, theta_dot, phi_dot = z

        # Assign given state for internal computations
        self.set_state(z)

        # Compute accelerations q_ddot
        q_ddot = self._compute_q_ddot(u)
        # if not np.any(np.isnan(q_ddot)):
        #     print("q_ddot = {}".format(q_ddot))

        # Return z_dot
        return np.array([x_dot, y_dot, theta_dot, phi_dot,
                         q_ddot[0], q_ddot[1], q_ddot[2], q_ddot[3]])

    def kinetic_energy(self, z=None):
        """
        Computes the kinetic energy of the system (assuming the given state z).

        :param z: System state (if None, then the internal state of the model is used)
        :return: Kinetic energy T of the system in J
        """
        if z is None:
            x, y, th, ph, x_d, y_d, th_d, ph_d = self.get_state()
        else:
            x, y, th, ph, x_d, y_d, th_d, ph_d = z

        cTh = np.cos(th)
        sTh = np.sin(th)
        cPh = np.cos(ph)
        sPh = np.sin(ph)

        # velocities of pendulum mass point
        p_x_d = x_d + self.L * (cTh * cPh * th_d - sTh * sPh * ph_d)
        p_y_d = y_d + self.L * (cTh * sPh * th_d + sTh * cPh * ph_d)
        p_z_d = - self.L * (sTh * th_d)

        v_sq_cart = x_d ** 2 + y_d ** 2
        v_sq_pend = p_x_d ** 2 + p_y_d ** 2 + p_z_d ** 2

        T_cart = 0.5 * self.M_c * v_sq_cart
        T_pend = 0.5 * self.M_p * v_sq_pend

        return T_cart + T_pend

    def potential_energy(self, z=None):
        """
        Computes the potential energy of the system (assuming the given state z).
        The reference potential lies at z = -L, i.e. U(z=-L) = 0.

        :param z: System state (if None, then the internal state of the model is used).
        :return: Potential energy U of the system in J.
        """
        if z is None:
            th = self.theta
        else:
            th = z[2]

        # Reference potential at z = 0, i.e. U(z=-L) = 0
        U = self.M_p * self.G * self.L * (np.cos(th) + 1.)

        return U

    def compute_energy(self, z=None):
        """
        Returns the total (mechanical) energy E = T + V [J] of the system

        :param z: System state (if None, then the internal state of the model is used).
        :return: Total (mechanical) system energy E.
        """
        return self.kinetic_energy(z) + self.potential_energy(z)


class Simulator:
    """
    Simulates the dynamics of a given system numerically.
    """

    def __init__(self, model, dt=0.005, t_sim=10.):
        """
        Constructor for the simulator.

        :param model: a system dynamics model.
        :param dt: time step size
        :param t_sim: total simulation time
        """

        self.model = model
        self.dt = dt        # if too large, numerical simulation might become unstable!
        self.t_sim = t_sim

        # simulated state trajectory
        self.history = []

    def _residual(self, z_candidate, z_curr, u):
        """
        Computes the residual r(z_candidate) = z_candidate - (z_curr + dt * f(z_candidate, u)) .
        Used for the Newton-Raphson method in the implicit Euler integration z_next = z_curr + dt * f(z_next) .

        :param z_candidate: candidate for next state vector
        :param z_curr: current state vector
        :param u: external control input.

        :return: residual r(z_candidate)
        """
        # Evaluate f(z_candidate, u)
        f_val = self.model.dynamics(z_candidate, u)

        return z_candidate - (z_curr + self.dt * f_val)

    def _jacobian_fd(self, z_candidate, z_curr, u, delta=1e-6, fd_type="central"):
        """
        Approximates Jacobian of residual r(z_candidate) = z_candidate - (z_curr + dt * f(z_candidate, u)) = 0
        by means of finite differences.
        Used for the Newton-Raphson method in the implicit Euler integration z_next = z_curr + dt * f(z_next) .

        :param z_candidate: candidate for next state vector
        :param z_curr: current state vector
        :param u: external control input.
        :param delta: finite difference step size
        :param fd_type: type of finite differences, either central (more accurate), forward or backward (less expensive)

        :return: approximated Jacobian of residual r(z_candidate)
        """
        n = z_candidate.size
        J = np.zeros((n, n))

        if fd_type == "central":
            # Central difference: J[:,i] ≈ ( r(z+delta*e_i) - r(z-delta*e_i) ) / (2*delta)
            for j in range(n):
                z_fwd = z_candidate.copy()
                z_bwd = z_candidate.copy()
                z_fwd[j] += delta
                z_bwd[j] -= delta
                r_fwd = self._residual(z_fwd, z_curr, u)
                r_bwd = self._residual(z_bwd, z_curr, u)
                J[:, j] = (r_fwd - r_bwd) / (2.*delta)

        elif fd_type == "forward":
            # Forward difference: J[:,i] ≈ ( r(z+delta*e_i) - r(z) ) / delta
            r = self._residual(z_candidate, z_curr, u)
            for j in range(n):
                z_fwd = z_candidate.copy()
                z_fwd[j] += delta
                r_fwd = self._residual(z_fwd, z_curr, u)
                J[:, j] = (r_fwd - r) / delta

        elif fd_type == "backward":
            # Backward difference: J[:,i] ≈ ( r(z) - r(z-delta*e_i) ) / delta
            r = self._residual(z_candidate, z_curr, u)
            for j in range(n):
                z_bwd = z_candidate.copy()
                z_bwd[j] -= delta
                r_bwd = self._residual(z_bwd, z_curr, u)
                J[:, j] = (r - r_bwd) / delta

        else:
            raise ValueError("Unknown finite difference type '{}'!".format(fd_type))

        return J

    def step(self, u, method="ImplEuler", max_iter=10, tol=1e-6, alpha_min=1e-2):
        """
        Performs a single time step simulation.

        :param u: external control input.
        :param method: integration method to use. Euler, RK4, their semi-implicit counterparts (Euler-SI, RK4-SI)
        and implicit Euler (ImplEuler) are available. (Only implicit Euler seems to run stably.)
        :param max_iter: maximum number of iterations for Newton-Raphson method (only relevant for implicit Euler)
        :param tol: tolerance for Newton-Raphson method (only relevant for implicit Euler)
        :param alpha_min: minimum Newton step size for Newton-Raphson method (only relevant for implicit Euler)

        :return: updated state vector z = [x, y , theta, phi, x_dot, y_dot, theta_dot, phi_dot]^T
        """

        # Construct current state vector
        z = self.model.get_state()

        if method == "RK4" or method == "RK4-SI":
            # Runge–Kutta 4 integration
            k1 = self.model.dynamics(z, u)
            k2 = self.model.dynamics(z + 0.5 * self.dt * k1, u)
            k3 = self.model.dynamics(z + 0.5 * self.dt * k2, u)
            k4 = self.model.dynamics(z + self.dt * k3, u)

            z_new = z + self.dt * (k1 + 2*k2 + 2*k3 + k4) / 6.0

            if method == "RK4-SI":
                # Semi-implicit update of q with updated (new) q_dot
                z_new[:4] = z[:4] + self.dt * z_new[4:]

        elif method == "Euler" or method == "Euler-SI":
            # Explicit Euler integration
            z_new = z + self.dt * self.model.dynamics(z, u)

            if method == "Euler-SI":
                # Semi-implicit update of q with updated (new) q_dot
                z_new[:4] = z[:4] + self.dt * z_new[4:]

        elif method == "ImplEuler":
            # Implicit Euler integration z_next = z_curr + dt * f(z_next)

            # Take current state z as initial guess for next state z_next
            z_guess = z.copy()

            # Solve for z_next by using iterative Newton-Raphson method on the equation r(z_guess) = 0
            for _ in range(max_iter):
                r = self._residual(z_guess, z, u)

                # Check for sufficient convergence of the residual (termination criterion)
                norm_r = np.linalg.norm(r)
                if norm_r < tol:
                    break

                # Assume linear Taylor approximation of residual r(z_guess) ≈ r(z_guess) + J(z_guess) * (z_guess - z)
                # Solve linear matrix equation J(z_guess) * (z_guess - z) = -r(z_guess) for (z_guess - z)
                J = self._jacobian_fd(z_guess, z, u)
                try:
                    newton_step = np.linalg.solve(J, -r)
                except np.linalg.LinAlgError:
                    # in case Jacobian is singular, solve corresponding least-squares problem
                    newton_step = np.linalg.lstsq(J, -r, rcond=1e-12)[0]

                # Line search on Newton step length alpha
                alpha = 1.
                while alpha > alpha_min:
                    # Check whether current alpha leads to better guess for next state
                    trial = z_guess + alpha * newton_step
                    r_trial = self._residual(trial, z, u)
                    if np.linalg.norm(r_trial) < norm_r:
                        z_guess = trial
                        break
                    # ...halve alpha if it does not lead to better guess
                    alpha *= 0.5
                else:
                    # if loop is exited without break, perform a tiny Newton step with alpha_min as Newton step length
                    z_guess += alpha_min*newton_step

            z_new = z_guess

        else:
            raise NotImplementedError("Method '{}' not recognized!".format(method))

        # Assign new state for internal computations
        self.model.set_state(z_new)

        # Save state
        self.history.append(z_new)
        return z_new

    def simulate(self, u_fun=None, method="RK4"):
        """
        Simulate system dynamics with optional control input u_fun.

        :param u_fun: control function
        :param method: integration method to use. RK4, Euler, semi-implicit Euler (Euler-SI),
        semi-implicit RK4 (RK4-SI) and implicit Euler (ImplEuler or ImplEuler-NR) are available.
        (There is numerical damping in case of implicit Euler which prevents numerical instability.)

        :return: trajectory of minimal coordinates q
        """

        # Clear the simulation history
        self.history = []

        n_steps = int(self.t_sim / self.dt)
        for k in range(n_steps):
            t = k * self.dt
            # print("time {}".format(t))
            u = u_fun(t) if u_fun is not None else None
            self.step(u, method)

        self.history = np.array(self.history)
        return self.history

    def plot_states(self):
        """
        Plots each system state over time.

        :return:
        """
        if len(self.history) == 0:
            raise RuntimeError("Run simulate() first.")

        time = np.arange(0, self.t_sim, self.dt)
        if len(time) > len(self.history):
            time = time[:len(self.history)]
        elif len(time) < len(self.history):
            self.history = self.history[:len(time)]

        fig, axs = plt.subplots(4, 2, figsize=(12, 10))
        fig.suptitle('Cart-Pendulum State Evolutions')

        labels = [
            r"$x$ in m", r"$y$ in m", r"$\theta$ in rad", r"$\varphi$ in rad",
            r"$\dot{x}$ in m/s", r"$\dot{y}$ in m/s", r"$\dot{\Theta}$ in rad/s", r"$\dot{\varphi}$ in rad/s"
        ]

        decimal_places = 2
        formatter = ticker.StrMethodFormatter(f"{{x:0.{decimal_places}f}}")

        for i in range(8):
            row = i % 4
            col = int(i > 3)
            axs[row, col].plot(time, self.history[:, i])
            axs[row, col].set_ylabel(labels[i])
            axs[row, col].grid(True)

            axs[row, col].yaxis.set_major_formatter(formatter)

        axs[3, 0].set_xlabel(r"$t$ in s")
        axs[3, 1].set_xlabel(r"$t$ in s")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

    def plot_energy(self):
        """
        Computes and plots the kinetic, potential and total (mechanical) energy over time for the simulated system
        dynamics.

        :return:
        """
        if len(self.history) == 0:
            raise RuntimeError("Run simulate() first.")

        # Time axis
        n_steps = len(self.history)
        t_arr = np.arange(n_steps) * self.dt

        T_arr = np.zeros(n_steps)
        U_arr = np.zeros(n_steps)
        E_arr = np.zeros(n_steps)

        for k, z_k in enumerate(self.history):
            T_arr[k] = self.model.kinetic_energy(z_k)
            U_arr[k] = self.model.potential_energy(z_k)
            E_arr[k] = self.model.compute_energy(z_k)

        # Plot energies
        plt.figure(figsize=(8, 4))
        plt.plot(t_arr, T_arr, label="Kinetic Energy $T$")
        plt.plot(t_arr, U_arr, label="Potential Energy $U$")
        plt.plot(t_arr, E_arr, label="Total Energy $E=T+U$", linewidth=2)
        plt.xlabel("Time [s]")
        plt.ylabel("Energy [J]")
        plt.title("System Energy over Time")
        plt.legend(loc='lower right')
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def animate(self, speed=15, cart_size=0.5, save=False):
        """
        Animates the system dynamics of the model.

        :param speed: animation speed
        :param cart_size: edge length of the cube-shaped cart
        :param save: boolean which indicates whether animation file is saved or not

        :return: the animation
        """
        if len(self.history) == 0:
            raise RuntimeError("Run simulate() first.")

        X, Y, TH, PH, _, _, _, _ = self.history.T
        L = self.model.L

        # Compute pendulum tip path
        tip_x = X + L * np.sin(TH) * np.cos(PH)
        tip_y = Y + L * np.sin(TH) * np.sin(PH)
        tip_z = L * np.cos(TH)
        cs = cart_size / 2

        fig = plt.figure(figsize=(12, 9))
        ax_3d = fig.add_subplot(221, projection='3d')
        ax_3d.set_xlim(-3, 3)
        ax_3d.set_ylim(-3, 3)
        ax_3d.set_zlim(-cart_size, 6.-cart_size)
        ax_3d.set_xlabel('X in m');
        ax_3d.set_ylabel('Y in m');
        ax_3d.set_zlabel('Z in m')
        ax_3d.set_title("3D Cart–Pendulum Animation")

        # Ground plane
        x_plane = np.linspace(ax_3d.get_xlim()[0], ax_3d.get_xlim()[1], 2)
        y_plane = np.linspace(ax_3d.get_ylim()[0], ax_3d.get_ylim()[1], 2)
        X_plane, Y_plane = np.meshgrid(x_plane, y_plane)
        Z_plane = np.full_like(X_plane, -cart_size)
        ax_3d.plot_surface(X_plane, Y_plane, Z_plane, color='lightgray', alpha=0.7, rstride=1, cstride=1)

        # Time display
        time_text = ax_3d.text2D(0., 0.9, '', transform=ax_3d.transAxes)

        # Pendulum rod & tip
        pend_line_3d, = ax_3d.plot([], [], [], 'r-', lw=2)
        tip_point_3d, = ax_3d.plot([], [], [], 'ro', markersize=6)
        pendulum_path_line_3d, = ax_3d.plot([], [], [], 'r--', alpha=0.5, lw=1)

        cart_box_3d = [ax_3d.plot([], [], [], 'k-', lw=2)[0] for _ in range(12)]

        # Ground path for 3D plot
        path_line_3d, = ax_3d.plot([], [], [], 'b--', alpha=0.6, lw=1.5)

        # Cube edges relative to cart center
        cube_edges = [
            [[-cs, -cs, -cs], [cs, -cs, -cs]],
            [[cs, -cs, -cs], [cs, cs, -cs]],
            [[cs, cs, -cs], [-cs, cs, -cs]],
            [[-cs, cs, -cs], [-cs, -cs, -cs]],
            [[-cs, -cs, -cs], [-cs, -cs, cs]],
            [[cs, -cs, -cs], [cs, -cs, cs]],
            [[cs, cs, -cs], [cs, cs, cs]],
            [[-cs, cs, -cs], [-cs, cs, cs]],
            [[-cs, -cs, cs], [cs, -cs, cs]],
            [[cs, -cs, cs], [cs, cs, cs]],
            [[cs, cs, cs], [-cs, cs, cs]],
            [[-cs, cs, cs], [-cs, -cs, cs]],
        ]

        # 2D Projections
        ax_xy = fig.add_subplot(222)
        ax_xy.set_xlim(-3, 3)
        ax_xy.set_ylim(-3, 3)
        ax_xy.set_xlabel('X in m')
        ax_xy.set_ylabel('Y in m')
        ax_xy.set_title('XY-Plane Projection')
        ax_xy.set_aspect('equal', adjustable='box')
        ax_xy.grid(True)
        # Replace marker with a Rectangle for consistent scaling and positioning
        cart_xy = plt.Rectangle((0, 0), 0, 0, fc='k')
        ax_xy.add_patch(cart_xy)
        pend_line_xy, = ax_xy.plot([], [], 'r-', lw=2)
        tip_point_xy, = ax_xy.plot([], [], 'ro', markersize=6)
        path_line_xy, = ax_xy.plot([], [], 'b--', alpha=0.6, lw=1.5)

        ax_yz = fig.add_subplot(223)
        ax_yz.set_xlim(-3, 3)
        ax_yz.set_ylim(-cart_size, 3.)
        ax_yz.set_xlabel('Y in m')
        ax_yz.set_ylabel('Z in m')
        ax_yz.set_title('YZ-Plane Projection')
        ax_yz.set_aspect('equal', adjustable='box')
        ax_yz.grid(True)
        cart_yz = plt.Rectangle((0, 0), 0, 0, fc='k')
        ax_yz.add_patch(cart_yz)
        pend_line_yz, = ax_yz.plot([], [], 'r-', lw=2)
        tip_point_yz, = ax_yz.plot([], [], 'ro', markersize=6)

        ax_xz = fig.add_subplot(224)
        ax_xz.set_xlim(-3, 3)
        ax_xz.set_ylim(-cart_size, 3.)
        ax_xz.set_xlabel('X in m')
        ax_xz.set_ylabel('Z in m')
        ax_xz.set_title('XZ-Plane Projection')
        ax_xz.set_aspect('equal', adjustable='box')
        ax_xz.grid(True)
        cart_xz = plt.Rectangle((0, 0), 0, 0, fc='k')
        ax_xz.add_patch(cart_xz)
        pend_line_xz, = ax_xz.plot([], [], 'r-', lw=2)
        tip_point_xz, = ax_xz.plot([], [], 'ro', markersize=6)

        plt.tight_layout()

        def init():
            """
            Initializes the animation frame.

            :return: Initial frame
            """
            for line in cart_box_3d:
                line.set_data([], [])
                line.set_3d_properties([])
            pend_line_3d.set_data([], [])
            pend_line_3d.set_3d_properties([])
            tip_point_3d.set_data([], [])
            tip_point_3d.set_3d_properties([])
            pendulum_path_line_3d.set_data([], [])
            pendulum_path_line_3d.set_3d_properties([])
            path_line_3d.set_data([], [])
            path_line_3d.set_3d_properties([])
            time_text.set_text('')

            cart_xy.set_width(0) # Hide the rectangle initially
            pend_line_xy.set_data([], [])
            tip_point_xy.set_data([], [])
            path_line_xy.set_data([], [])

            cart_yz.set_width(0)
            pend_line_yz.set_data([], [])
            tip_point_yz.set_data([], [])

            cart_xz.set_width(0)
            pend_line_xz.set_data([], [])
            tip_point_xz.set_data([], [])
            return cart_box_3d + [pend_line_3d, tip_point_3d, pendulum_path_line_3d, path_line_3d, time_text, \
                                  cart_xy, pend_line_xy, tip_point_xy, path_line_xy,
                                  pend_line_yz, tip_point_yz,
                                  pend_line_xz, tip_point_xz, cart_yz, cart_xz]

        def update(i):
            """
            Updates the animation frame.

            :param i: time step index

            :return: Updated frame
            """
            # Cart position
            cx, cy = X[i], Y[i]
            cz = -cs

            # Update cube (cart)
            for line, e in zip(cart_box_3d, cube_edges):
                p1 = np.array(e[0]) + np.array([cx, cy, cz])
                p2 = np.array(e[1]) + np.array([cx, cy, cz])
                line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
                line.set_3d_properties([p1[2], p2[2]])

            # Update pendulum 3D
            pend_line_3d.set_data([cx, tip_x[i]], [cy, tip_y[i]])
            pend_line_3d.set_3d_properties([0, tip_z[i]])

            tip_point_3d.set_data([tip_x[i]], [tip_y[i]])
            tip_point_3d.set_3d_properties([tip_z[i]])

            # Update pendulum path (last 50 points)
            path_length = 50 # Number of points to show in the path
            start_idx = max(0, i - path_length)
            pendulum_path_line_3d.set_data(tip_x[start_idx:i], tip_y[start_idx:i])
            pendulum_path_line_3d.set_3d_properties(tip_z[start_idx:i])

            # Ground path 3D
            path_line_3d.set_data(X[:i], Y[:i])
            path_line_3d.set_3d_properties(np.full(i, -cart_size))

            # Update time display
            t = i * self.dt
            time_text.set_text(f'Time: {t:.2f} s')

            # Update 2D projections
            # XY-plane
            # Position the rectangle with its bottom-left corner at (cx - cs, cy - cs)
            cart_xy.set_xy((cx - cs, cy - cs))
            cart_xy.set_width(cart_size); cart_xy.set_height(cart_size)
            pend_line_xy.set_data([cx, tip_x[i]], [cy, tip_y[i]])
            tip_point_xy.set_data([tip_x[i]], [tip_y[i]])
            path_line_xy.set_data(X[:i], Y[:i])

            # YZ-plane
            cart_yz.set_xy((cy - cs, -cart_size))
            cart_yz.set_width(cart_size)
            cart_yz.set_height(cart_size)
            pend_line_yz.set_data([cy, tip_y[i]], [0, tip_z[i]])
            tip_point_yz.set_data([tip_y[i]], [tip_z[i]])

            # XZ-plane
            cart_xz.set_xy((cx - cs, -cart_size))
            cart_xz.set_width(cart_size)
            cart_xz.set_height(cart_size)
            pend_line_xz.set_data([cx, tip_x[i]], [0, tip_z[i]])
            tip_point_xz.set_data([tip_x[i]], [tip_z[i]])

            return cart_box_3d + [pend_line_3d, tip_point_3d, pendulum_path_line_3d, path_line_3d, time_text,
                                  cart_xy, pend_line_xy, tip_point_xy, path_line_xy,
                                  pend_line_yz, tip_point_yz, pend_line_xz, tip_point_xz, cart_yz, cart_xz]

        ani = FuncAnimation(fig, update, frames=len(X),
                            init_func=init, interval=1000*self.dt/speed,
                            blit=True)

        # ToDo: saving animation does not work...
        if save:
            target_dir = os.path.join("..", "data", "ani")

            # Create the target directory if it doesn't exist
            os.makedirs(target_dir, exist_ok=True)

            timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"cart_pendulum_3D_{timestamp}.mp4"

            relative_filepath = os.path.join(target_dir, filename)

            try:
                # Use 'ffmpeg' writer and specify codec and pixel format
                ani.save(relative_filepath, writer='ffmpeg', fps=30,
                         extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])

                print(f"Animation successfully configured to save to: {relative_filepath}")
            except NameError:
                raise RuntimeError("The animation object (ani) is not defined. "
                                   "Ensure your simulation or plotting code has run successfully.")

        # Adjust layout to prevent overlapping titles/labels
        plt.tight_layout()
        plt.show()
        return ani


def dummy_controller(t, y=None):
    """
    A simple control law for testing purposes.
    Exerts a small push in x direction for 1 s.

    :param t: time
    :param y: measurement

    :return: controller output
    """
    Fx = -5.0 if t < 1.0 else 0.0
    Fy = 0.0
    tau_th = 0.0
    tau_ph = 0.0

    return np.array([Fx, Fy, tau_th, tau_ph])

# ---------------- example usage ----------------
if __name__ == "__main__":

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
    model = CartPendulum3D(z0)
    sim = Simulator(model, dt=0.005, t_sim=10.0)

    # Simulate system dynamics of the cart-pendulum model
    # sim.simulate(u_fun=dummy_controller, method="ImplEuler")
    sim.simulate(method="ImplEuler")

    # Visual check of energy conservation / dissipation
    sim.plot_energy()

    # Animate system dynamics
    sim.animate(speed=100, save=False)

    # Plot state trajectory
    # sim.plot_states()
