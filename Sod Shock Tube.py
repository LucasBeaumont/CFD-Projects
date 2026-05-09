import numpy as np
import matplotlib.pyplot as plt
import os
save_dir = r"C:\Users\lucas\Desktop\AERO 455\Final Project\Question 1\Figures Sod's Shock Tube"
os.makedirs(save_dir, exist_ok=True)

# Sod shock tube problem

gamma = 1.4
Nx = [10, 20]
#Nx = [10, 20, 40, 80, 160, 320, 640]
dt = 1E-3
t = 0
T_final = 0.2

# Domain
xL, xR = -1.0, 1.0

# Left and right states
rhoL, uL, pL = 1.0, 0.0, 1.0
rhoR, uR, pR = 0.125, 0.0, 0.1

Nt = int(T_final / dt)

plt.figure(1)
plt.figure(2)
plt.figure(3)

for i in range(len(Nx)):

    w = np.zeros((3, Nx[i]))
    F = np.zeros((3, Nx[i]))
    Fc = np.zeros((3, Nx[i] - 1))
    s = np.zeros(Nx[i] - 1)

    X = np.linspace(xL, xR, Nx[i])
    dx = (xR - xL) / (Nx[i] - 1)
    CFL = dt / dx

    # Initial conditions
    for j in range(0, Nx[i]):
        if j < Nx[i] / 2:
            w[:, j] = [rhoL, rhoL * uL, (pL / (gamma - 1)) + 0.5 * rhoL * uL**2]
        else:
            w[:, j] = [rhoR, rhoR * uR, (pR / (gamma - 1)) + 0.5 * rhoR * uR**2]

    for n in range(0, Nt - 1):
        w_new = w.copy()

        w[:, 0] = [rhoL, rhoL * uL, (pL / (gamma - 1)) + 0.5 * rhoL * uL**2]
        w[:, Nx[i] - 1] = [rhoR, rhoR * uR, (pR / (gamma - 1)) + 0.5 * rhoR * uR**2]

        for k in range(Nx[i]):
            rho = w[0, k]
            vel = w[1, k] / w[0, k]
            press = (gamma - 1) * (w[2, k] - 0.5 * w[1, k]**2 / w[0, k])

            F[:, k] = [rho * vel, rho * vel**2 + press, vel * (w[2, k] + press)]

        for m in range(Nx[i] - 1):
            rhoLm = w[0, m]
            uLm = w[1, m] / w[0, m]
            pLm = (gamma - 1) * (w[2, m] - 0.5 * w[1, m]**2 / w[0, m])

            rhoRm = w[0, m + 1]
            uRm = w[1, m + 1] / w[0, m + 1]
            pRm = (gamma - 1) * (w[2, m + 1] - 0.5 * w[1, m + 1]**2 / w[0, m + 1])

            cL = np.sqrt(gamma * pLm / rhoLm)
            cR = np.sqrt(gamma * pRm / rhoRm)

            s[m] = max(abs(uLm) + cL, abs(uRm) + cR)

            Fc[:, m] = 0.5 * (F[:, m] + F[:, m + 1]) - 0.5 * s[m] * (w[:, m + 1] - w[:, m])

        for z in range(1, Nx[i] - 1):
            w_new[:, z] = w[:, z] - (Fc[:, z] - Fc[:, z - 1]) * dt / dx

        w_new[:, 0] = [rhoL, rhoL * uL, (pL / (gamma - 1)) + 0.5 * rhoL * uL**2]
        w_new[:, Nx[i] - 1] = [rhoR, rhoR * uR, (pR / (gamma - 1)) + 0.5 * rhoR * uR**2]

        w = w_new

    plt.figure(1)
    plt.plot(X, w[0, :], label=f'N = {Nx[i]} CFL = {CFL:.4f}')

    plt.figure(2)
    plt.plot(X, w[1, :] / w[0, :], label=f'N = {Nx[i]} CFL = {CFL:.4f}')

    plt.figure(3)
    plt.plot(X, (gamma - 1) * (w[2, :] - 0.5 * w[1, :]**2 / w[0, :]), label=f'N = {Nx[i]} CFL = {CFL:.4f}' )

plt.figure(1)
plt.title(f'Density @ t = {T_final}')
plt.xlabel('Position')
plt.ylabel('Density')
plt.legend()
plt.savefig(os.path.join(save_dir, f'density_t{T_final}.png'), dpi=300)

plt.figure(2)
plt.title(f'Velocity @ t = {T_final}')
plt.xlabel('Position')
plt.ylabel('Velocity')
plt.legend()
plt.savefig(os.path.join(save_dir, f'density_t{T_final}.png'), dpi=300)

plt.figure(3)
plt.title(f'Pressure @ t = {T_final}')
plt.xlabel('Position')
plt.ylabel('Pressure')
plt.legend()
plt.savefig(os.path.join(save_dir, f'density_t{T_final}.png'), dpi=300)

plt.show()