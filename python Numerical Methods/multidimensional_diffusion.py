"""2D explicit diffusion equation.

Converted from "Multidimensional Diffusion.m". Solves T_t = beta*(T_xx+T_yy)
on a square grid with fixed boundary conditions.
"""

import numpy as np
import matplotlib.pyplot as plt


def run_multidimensional_diffusion(n: int = 10):
    # Grid and domain
    m = n
    x0, xinf = 0.0, 1.0
    y0, yinf = 0.0, 1.0

    beta = 1.0
    t0 = 0.0
    tf = 10.0

    h = (xinf - x0) / (n - 1)

    # Stability condition for 2D explicit diffusion: r = beta*dt/h^2 <= 1/4
    r = 0.20
    dt = r * h**2 / beta
    nt = int(np.ceil((tf - t0) / dt))

    # Boundary conditions
    T_top = 1.0
    T_bottom = 1.0
    T_left = 0.0
    T_right = 0.0

    temp = np.zeros((n, m))
    temp[:, 0] = T_left
    temp[:, -1] = T_right
    temp[0, :] = T_top
    temp[-1, :] = T_bottom

    for _ in range(nt):
        temp_new = temp.copy()
        temp_new[1:-1, 1:-1] = temp[1:-1, 1:-1] + r * (
            temp[2:, 1:-1] - 2.0 * temp[1:-1, 1:-1] + temp[:-2, 1:-1]
            + temp[1:-1, 2:] - 2.0 * temp[1:-1, 1:-1] + temp[1:-1, :-2]
        )

        temp_new[:, 0] = T_left
        temp_new[:, -1] = T_right
        temp_new[0, :] = T_top
        temp_new[-1, :] = T_bottom
        temp = temp_new

    x = np.linspace(x0, xinf, m)
    y = np.linspace(y0, yinf, n)
    X, Y = np.meshgrid(x, y)

    plt.figure()
    contour = plt.contourf(X, Y, temp, levels=20)
    plt.colorbar(contour)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Temperature Distribution at t = 10 (n = {n})")
    plt.tight_layout()
    plt.show()

    return X, Y, temp


if __name__ == "__main__":
    run_multidimensional_diffusion(n=10)
