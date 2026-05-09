"""Linear advection grid refinement study.

Converted from "Linear Advection.m". Solves u_t + a*u_x = 0 on a periodic
domain using a first-order upwind scheme and computes an E1 error norm.
"""

import numpy as np
import matplotlib.pyplot as plt


def exact_solution(x: np.ndarray, a: float, T: float) -> np.ndarray:
    return np.exp(-400.0 * (np.mod(x - a * T, 1.0) - 0.2) ** 2)


def run_linear_advection():
    L = 1.0
    a = 1.0
    T = 0.6

    dx_list = np.array([1 / 10, 1 / 20, 1 / 40, 1 / 80, 1 / 160], dtype=float)
    dt_list = np.array([1 / 20, 1 / 40, 1 / 80, 1 / 160, 1 / 320], dtype=float)
    e1_errors = []

    plt.figure()

    for dx, dt in zip(dx_list, dt_list):
        lam = a * dt / dx
        if abs(lam) > 1.0:
            raise ValueError(f"Unstable upwind CFL={lam:.3f}; use smaller dt or larger dx.")

        x = np.arange(0.0, L, dx)
        u = np.exp(-400.0 * (x - 0.2) ** 2)

        nt = round(T / dt)

        for _ in range(nt):
            u_left = np.roll(u, 1)
            u = u - lam * (u - u_left)

        plt.plot(x, u, linewidth=1.5, label=f"dx = {dx:g}")
        u_exact_grid = exact_solution(x, a, T)
        e1_errors.append(np.sum(np.abs(u - u_exact_grid)) / len(x))

    x_exact = np.linspace(0.0, 1.0, 2000)
    plt.plot(x_exact, exact_solution(x_exact, a, T), "k--", linewidth=2, label="Exact")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title("Linear Advection: Grid Refinement Study")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    e1_errors = np.array(e1_errors)
    print("      dx        E1 error")
    for dx, err in zip(dx_list, e1_errors):
        print(f"{dx:10.6e}  {err:14.6e}")

    plt.figure()
    plt.loglog(dx_list, e1_errors, "o-", linewidth=2, markersize=8)
    plt.xlabel(r"$\Delta x$")
    plt.ylabel(r"$E_1$ error norm")
    plt.title("Convergence of Upwind Scheme")
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_linear_advection()
