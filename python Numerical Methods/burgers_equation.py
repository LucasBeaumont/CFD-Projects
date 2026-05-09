"""Burgers equation grid refinement study.

Converted from the MATLAB/Octave script "Burgers Equation.m".
Solves u_t + (u^2/2)_x = 0 on a periodic domain using a first-order
upwind finite-volume style update.
"""

import numpy as np
import matplotlib.pyplot as plt


def run_burgers_equation():
    L = 1.0  # periodic domain length
    T = 2.0  # final time

    dx_list = np.array([1 / 10, 1 / 20, 1 / 40, 1 / 80, 1 / 160], dtype=float)
    dt_list = np.array([1 / 20, 1 / 40, 1 / 80, 1 / 160, 1 / 320], dtype=float)

    plt.figure()

    for dx, dt in zip(dx_list, dt_list):
        x = np.arange(0.0, L, dx)
        u = np.exp(-400.0 * (x - 0.2) ** 2)

        nt = round(T / dt)

        for _ in range(nt):
            u_left = np.roll(u, 1)  # periodic u_{i-1}
            flux = 0.5 * u**2
            flux_left = 0.5 * u_left**2
            u = u - (dt / dx) * (flux - flux_left)

        plt.plot(x, u, linewidth=1.5, label=f"dx = {dx:g}")

    plt.xlabel("x")
    plt.ylabel("u")
    plt.title("Burgers Equation: Grid Refinement Study")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_burgers_equation()
