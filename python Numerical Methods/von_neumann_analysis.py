"""Von Neumann analysis and central-difference advection test.

Converted from "Von Nenmann Analysis(1).m". The filename typo is corrected in
Python, but the numerical content is preserved.
"""

import numpy as np
import matplotlib.pyplot as plt


def run_von_neumann_analysis():
    cfl_values = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    beta = np.linspace(0.0, np.pi, 200)

    plt.figure()
    for cfl in cfl_values:
        G = 1.0 - 1j * cfl * np.sin(beta)
        plt.plot(beta, np.abs(G), linewidth=2, label=f"CFL={cfl:g}")

    plt.xlabel(r"$\beta$")
    plt.ylabel(r"$|G|$")
    plt.title("Amplification Factor for Central Difference Scheme")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    alpha = 1.0
    dx = 1.0 / 20.0
    x = np.linspace(0.0, 1.0, 21)  # kept as in original file
    cfl_test_values = [1e-4, 0.2, 0.4]

    plt.figure()
    for s in cfl_test_values:
        dt = s * dx / alpha
        nt = round(1.0 / dt)

        u = np.exp(-400.0 * (x - 0.2) ** 2)

        for _ in range(nt):
            u = u - 0.5 * s * (np.roll(u, -1) - np.roll(u, 1))

        plt.plot(x, u, linewidth=1.5, label=f"CFL={s:g}")

    plt.xlabel("x")
    plt.ylabel("u(x,T=1)")
    plt.title("Final Solution at T=1 Using Central Difference Scheme")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_von_neumann_analysis()
