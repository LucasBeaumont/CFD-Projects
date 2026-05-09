"""1D diffusion equation grid refinement study.

Converted from the MATLAB/Octave script "Diffusion Equation.m".
Solves u_t = beta*u_xx on a periodic domain using an explicit central
finite-difference scheme.
"""

import numpy as np
import matplotlib.pyplot as plt


def initial_condition(x: np.ndarray, L: float) -> np.ndarray:
    return np.exp(-80.0 * (x - L / 2.0) ** 2)


def run_diffusion_equation():
    L = 1.0
    beta = 0.01
    T = 1.0

    dx_list = np.array([1 / 10, 1 / 20, 1 / 40, 1 / 80, 1 / 160], dtype=float)
    dt_list = np.array([1 / 40, 1 / 80, 1 / 160, 1 / 320, 1 / 640], dtype=float)

    plt.figure()

    for k, (dx, dt) in enumerate(zip(dx_list, dt_list)):
        lam = beta * dt / dx**2
        if lam > 0.5:
            raise ValueError(f"Unstable explicit diffusion number lambda={lam:.3f}; use smaller dt.")

        x = np.arange(0.0, L, dx)
        u = initial_condition(x, L)

        if k == 0:
            plt.plot(x, u, "k--", linewidth=1.5, label="Initial condition")

        nt = round(T / dt)

        for _ in range(nt):
            u_right = np.roll(u, -1)
            u_left = np.roll(u, 1)
            u = u + lam * (u_right - 2.0 * u + u_left)

        plt.plot(x, u, linewidth=1.5, label=f"dx = {dx:g}")

    plt.xlabel("x")
    plt.ylabel("u")
    plt.title("Diffusion Equation: Grid Refinement Study")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_diffusion_equation()
