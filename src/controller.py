import numpy as np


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