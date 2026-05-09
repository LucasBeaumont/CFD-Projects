"""Finite-difference derivative accuracy study.

Converted from "Finite Difference Scheme.m". Computes numerical first and
second derivatives of u(x)=sin(x) at xi=0.3 for progressively smaller dx.
"""

import numpy as np
import matplotlib.pyplot as plt


def run_finite_difference_scheme():
    xi = 0.3
    N = 6

    dx_values = []
    exact_u_prime = []
    num_u_prime = []
    err_u_prime = []
    exact_u_double_prime = []
    num_u_double_prime = []
    err_u_double_prime = []

    for i in range(N + 1):
        dx = 1.0 / (2.0**i)
        dx_values.append(dx)

        u1 = np.sin(np.array([xi, xi - dx, xi - 2.0 * dx, xi - 3.0 * dx]))
        u2 = np.sin(np.array([xi - 2.0 * dx, xi - dx, xi, xi + dx, xi + 2.0 * dx]))

        exact_1 = np.cos(xi)
        exact_2 = -np.sin(xi)

        num_1 = (11.0 / 6.0 * u1[0] - 3.0 * u1[1] + 3.0 / 2.0 * u1[2] - 1.0 / 3.0 * u1[3]) / dx
        # Fourth-order centered approximation for u''(xi).
        # The uploaded MATLAB file had sign errors in this stencil, so this uses
        # the standard coefficients: [-1/12, 4/3, -5/2, 4/3, -1/12].
        num_2 = (-1.0 / 12.0 * u2[0] + 4.0 / 3.0 * u2[1] - 5.0 / 2.0 * u2[2]
                 + 4.0 / 3.0 * u2[3] - 1.0 / 12.0 * u2[4]) / dx**2

        exact_u_prime.append(exact_1)
        num_u_prime.append(num_1)
        err_u_prime.append(abs(num_1 - exact_1))
        exact_u_double_prime.append(exact_2)
        num_u_double_prime.append(num_2)
        err_u_double_prime.append(abs(num_2 - exact_2))

    dx_values = np.array(dx_values)
    err_u_prime = np.array(err_u_prime)
    err_u_double_prime = np.array(err_u_double_prime)

    plt.figure()
    plt.loglog(dx_values, err_u_prime, "o-", linewidth=2, label="Error in u prime")
    plt.loglog(dx_values, err_u_double_prime, "s-", linewidth=2, label="Error in u double prime")
    plt.xlabel("dx")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.show()

    table = np.column_stack([
        dx_values,
        exact_u_prime,
        num_u_prime,
        err_u_prime,
        exact_u_double_prime,
        num_u_double_prime,
        err_u_double_prime,
    ])

    headers = ["dx", "exact u'", "num u'", "err u'", "exact u''", "num u''", "err u''"]
    print("  ".join(f"{h:>14}" for h in headers))
    for row in table:
        print("  ".join(f"{value:14.6e}" for value in row))


if __name__ == "__main__":
    run_finite_difference_scheme()
