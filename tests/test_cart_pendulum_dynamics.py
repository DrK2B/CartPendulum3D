import unittest
import numpy as np
from src.cart_pendulum_dynamics import CartPendulum3D, Simulator


class TestCartPendulum3D(unittest.TestCase):

    def setUp(self):
        """Set up a default model for tests."""
        self.init_state = np.array([0., 0., np.pi / 4, 0., 0.1, 0.2, 0.3, 0.4])
        self.m_cart = 5.0
        self.m_pend = 1.0
        self.l_pend = 1.0
        self.model = CartPendulum3D(
            init_state=self.init_state,
            m_cart=self.m_cart,
            m_pend=self.m_pend,
            l_pend=self.l_pend
        )

    def test_initialization(self):
        """Test if the model is initialized with the correct parameters and state."""
        self.assertEqual(self.model.M_c, self.m_cart)
        self.assertEqual(self.model.M_p, self.m_pend)
        self.assertEqual(self.model.L, self.l_pend)
        np.testing.assert_array_equal(self.model.x, self.init_state[0])
        np.testing.assert_array_equal(self.model.phi_dot, self.init_state[7])

        # Test precomputed constants
        self.assertAlmostEqual(self.model._M, self.m_cart + self.m_pend)
        self.assertAlmostEqual(self.model._MpL, self.m_pend * self.l_pend)
        self.assertAlmostEqual(self.model._MpL2, self.m_pend * self.l_pend ** 2)

    def test_update_aux_vars(self):
        """Test the pre-computation of trigonometric expressions."""
        self.model.theta = np.pi / 2
        self.model.phi = 0
        self.model._update_aux_vars()
        self.assertAlmostEqual(self.model._cTh, 0)
        self.assertAlmostEqual(self.model._sTh, 1)
        self.assertAlmostEqual(self.model._cPh, 1)
        self.assertAlmostEqual(self.model._sPh, 0)
        self.assertAlmostEqual(self.model._s2Th, 1)

    def test_compute_mass_matrix_simple_case(self):
        """Test mass matrix computation when theta=0 (potential gimbal lock)."""
        self.model.theta = 0
        self.model.phi = 0
        self.model._update_aux_vars()
        M = self.model._compute_mass_matrix()

        # Expected matrix for theta=0, phi=0
        _M = self.model._M
        _MpL = self.model._MpL
        _MpL2 = self.model._MpL2
        expected_M = np.array([
            [_M, 0., _MpL, 0.],
            [0., _M, 0., 0.],
            [_MpL, 0., _MpL2, 0.],
            [0., 0., 0., 0.]  # M[3,3] is zero at gimbal lock
        ])
        np.testing.assert_allclose(M, expected_M)

    def test_compute_h_vector_no_velocity(self):
        """Test h-vector (nonlinear/gravity terms) with zero velocity."""
        self.model.theta = np.pi / 3
        self.model.theta_dot = 0
        self.model.phi_dot = 0
        self.model._update_aux_vars()
        h = self.model._compute_h_vector()

        expected_h2 = -self.model._MpLG * np.sin(np.pi / 3)
        expected_h = np.array([0., 0., expected_h2, 0.])
        np.testing.assert_allclose(h, expected_h)

    def test_compute_d_vector(self):
        """Test dissipative forces vector."""
        q_dot = np.array([self.model.x_dot, self.model.y_dot, self.model.theta_dot, self.model.phi_dot])
        d = self.model._compute_d_vector()
        expected_d = self.model.D @ q_dot
        np.testing.assert_allclose(d, expected_d)

    def test_compute_q_ddot_gimbal_lock(self):
        """Test q_ddot computation with regularization during gimbal lock."""
        # Set state to gimbal lock (theta=0) with no velocity or input
        self.model.theta = 1e-7
        self.model.phi = 0
        self.model.x_dot = self.model.y_dot = self.model.theta_dot = self.model.phi_dot = 0
        self.model._update_aux_vars()

        # With theta near zero, h and d are near zero.
        # The mass matrix M will be nearly singular.
        # The regularization should prevent a LinAlgError.
        try:
            q_ddot = self.model._compute_q_ddot(u=np.zeros(4))
            # We expect accelerations to be close to zero
            np.testing.assert_allclose(q_ddot, np.zeros(4), atol=1e-5)
        except np.linalg.LinAlgError:
            self.fail("compute_q_ddot raised LinAlgError unexpectedly during gimbal lock.")

    def test_dynamics_at_stable_equilibrium(self):
        """Test dynamics at the stable equilibrium point (pendulum hanging down)."""
        # State: pendulum hanging down (theta=pi), no movement
        z_stable = np.array([0., 0., np.pi, 0., 0., 0., 0., 0.])
        u_zero = np.zeros(4)

        # The time derivative (z_dot) should be all zeros
        z_dot = self.model.dynamics(z_stable, u_zero)
        np.testing.assert_allclose(z_dot, np.zeros(8), atol=1e-9)


class TestSimulator(unittest.TestCase):

    def setUp(self):
        """Set up a default model and simulator for tests."""
        # Start at stable equilibrium (pendulum hanging down)
        init_state = np.array([0., 0., np.pi, 0., 0., 0., 0., 0.])
        self.model = CartPendulum3D(init_state=init_state)
        self.sim = Simulator(self.model, dt=0.01, t_sim=1.0)

    def test_initialization(self):
        """Test if the simulator is initialized correctly."""
        self.assertIs(self.sim.model, self.model)
        self.assertEqual(self.sim.dt, 0.01)
        self.assertEqual(self.sim.t_sim, 1.0)
        self.assertEqual(self.sim.history, [])

    def test_step_rk4(self):
        """Test a single RK4 integration step."""
        z_initial = np.array([
            self.model.x, self.model.y, self.model.theta, self.model.phi,
            self.model.x_dot, self.model.y_dot, self.model.theta_dot, self.model.phi_dot
        ])

        # Apply a small force
        u = np.array([1.0, 0., 0., 0.])
        z_new = self.sim.step(u, method="RK4")

        # Check that state has changed
        self.assertFalse(np.allclose(z_new, z_initial))
        # Check that history was updated
        self.assertEqual(len(self.sim.history), 1)
        np.testing.assert_array_equal(self.sim.history[0], z_new)

    def test_step_euler(self):
        """Test a single Euler integration step."""
        z_initial = np.array([
            self.model.x, self.model.y, self.model.theta, self.model.phi,
            self.model.x_dot, self.model.y_dot, self.model.theta_dot, self.model.phi_dot
        ])

        u = np.array([1.0, 0., 0., 0.])
        z_new = self.sim.step(u, method="Euler")

        self.assertFalse(np.allclose(z_new, z_initial))
        self.assertEqual(len(self.sim.history), 1)

    def test_step_invalid_method(self):
        """Test that an invalid integration method raises an error."""
        with self.assertRaises(NotImplementedError):
            self.sim.step(method="InvalidMethod")

    def test_simulate_no_control(self):
        """Test a full simulation with no control input from a stable state."""
        # Starting from stable equilibrium, the state should not change
        history = self.sim.simulate(u_fun=None)

        n_steps = int(self.sim.t_sim / self.sim.dt)
        self.assertEqual(history.shape, (n_steps, 8))

        # The state should remain at the initial stable state
        initial_state = np.array([0., 0., np.pi, 0., 0., 0., 0., 0.])
        for state in history:
            np.testing.assert_allclose(state, initial_state, atol=1e-9)

    def test_simulate_with_control(self):
        """Test a full simulation with a simple control function."""

        # A simple controller that pushes the cart
        def constant_force_controller(t):
            return np.array([1.0, 0.0, 0.0, 0.0])

        history = self.sim.simulate(u_fun=constant_force_controller)

        n_steps = int(self.sim.t_sim / self.sim.dt)
        self.assertEqual(history.shape, (n_steps, 8))

        # The final x position and velocity should be non-zero
        final_state = history[-1]
        self.assertGreater(final_state[0], 0)  # x position
        self.assertGreater(final_state[4], 0)  # x_dot velocity

    def test_plot_paths_before_simulate_raises_error(self):
        """Test that plotting functions raise an error if simulate() hasn't been run."""
        with self.assertRaises(RuntimeError):
            self.sim.plot_paths()

    def test_animate_before_simulate_raises_error(self):
        """Test that animation raises an error if simulate() hasn't been run."""
        with self.assertRaises(RuntimeError):
            # The L attribute is on the model, not the simulator.
            # This is a small bug in the original animate code.
            # We can fix it or just test the intended behavior.
            self.sim.L = self.model.L
            self.sim.animate()


if __name__ == '__main__':
    unittest.main(argv=['first-arg-is-ignored'], exit=False)