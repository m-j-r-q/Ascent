"""Fixed-step ODE integrators. f(t, x) must return dx/dt as a NumPy array."""


def euler_step(f, t, x, h):
    return x + h * f(t, x)


def rk4_step(f, t, x, h):
    k1 = f(t, x)
    k2 = f(t + 0.5 * h, x + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, x + 0.5 * h * k2)
    k4 = f(t + h, x + h * k3)
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
