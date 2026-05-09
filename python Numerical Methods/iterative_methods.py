"""Jacobi and Gauss-Seidel iterative methods.

Converted from "Iterative Methods.m". Solves Ax=b using Jacobi and
Gauss-Seidel iterations and plots the infinity-norm residual history.
"""

import numpy as np
import matplotlib.pyplot as plt


def jacobi(A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float):
    x = x0.copy()
    residual = b - A @ x
    history = [np.linalg.norm(residual, ord=np.inf)]
    iterations = [x.copy()]

    D = np.diag(np.diag(A))
    R = A - D

    while np.linalg.norm(residual, ord=np.inf) > tol:
        x = np.linalg.solve(D, b - R @ x)
        residual = b - A @ x
        iterations.append(x.copy())
        history.append(np.linalg.norm(residual, ord=np.inf))

    return x, np.column_stack(iterations), np.array(history)


def gauss_seidel(A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float):
    x = x0.copy()
    residual = b - A @ x
    history = [np.linalg.norm(residual, ord=np.inf)]
    iterations = [x.copy()]

    D = np.diag(np.diag(A))
    L = np.tril(A, k=-1)
    U = np.triu(A, k=1)

    while np.linalg.norm(residual, ord=np.inf) > tol:
        x = np.linalg.solve(D + L, b - U @ x)
        residual = b - A @ x
        iterations.append(x.copy())
        history.append(np.linalg.norm(residual, ord=np.inf))

    return x, np.column_stack(iterations), np.array(history)


def run_iterative_methods():
    A = np.array([
        [1.0, 0.1, -0.1],
        [0.1, 1.0, -0.2],
        [0.3, -0.2, 1.0],
    ])
    b = np.array([1.0, 1.0, 1.0])
    x0 = np.zeros(3)

    for tol in [1e-3, 1e-6, 1e-12]:
        x_jacobi, x_iter_jacobi, jacobi_history = jacobi(A, b, x0, tol)
        x_gs, x_iter_gs, gs_history = gauss_seidel(A, b, x0, tol)

        print(f"\nTolerance = {tol:g}")
        print("First 5 Jacobi iterations:")
        print(x_iter_jacobi[:, :5])
        print("First 5 Gauss-Seidel iterations:")
        print(x_iter_gs[:, :5])
        print("Jacobi solution:", x_jacobi)
        print("Gauss-Seidel solution:", x_gs)

        plt.figure()
        plt.semilogy(jacobi_history, "o-", label="Jacobi")
        plt.semilogy(gs_history, "s-", label="Gauss-Seidel")
        plt.xlabel("Iteration number")
        plt.ylabel(r"$||r||_\infty$")
        plt.title(f"Convergence History of Jacobi and Gauss-Seidel Methods tol = {tol:g}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    run_iterative_methods()
