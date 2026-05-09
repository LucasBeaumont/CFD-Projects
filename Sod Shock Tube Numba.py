import time
import math
import numpy as np
import matplotlib.pyplot as plt
import os
from numba import njit

save_dir = r"C:\Users\lucas\Desktop\AERO 455\Final Project\Question 1\Figures Sod's Shock Tube"
os.makedirs(save_dir, exist_ok=True)


# Sod shock tube problem

# Domain & Time
xL, xR = -1.0, 1.0
T_final = 0
Time_Print = 100

# Left and right states
rhoL, uL, pL = 1.0, 0.0, 1.0
rhoR, uR, pR = 0.125, 0.0, 0.1
gamma = 1.4
gm1 = gamma - 1.0

rhouL = rhoL * uL
rhouR = rhoR * uR
EL = (pL / gm1) + 0.5 * rhoL * uL**2
ER = (pR / gm1) + 0.5 * rhoR * uR**2

Nx_list = [10, 20, 40, 80, 160, 320, 640]


@njit(cache=True, fastmath=True)
def Initial_Conditions(w, Nx, rhoL, rhouL, EL, rhoR, rhouR, ER):
    half = Nx // 2
    for i in range(Nx):
        if i < half:
            w[0, i] = rhoL
            w[1, i] = rhouL
            w[2, i] = EL
        else:
            w[0, i] = rhoR
            w[1, i] = rhouR
            w[2, i] = ER


@njit(cache=True, fastmath=True)
def Boundary_Conditions(w, Nx, rhoL, rhouL, EL, rhoR, rhouR, ER):
    w[0, 0] = rhoL
    w[1, 0] = rhouL
    w[2, 0] = EL

    w[0, Nx - 1] = rhoR
    w[1, Nx - 1] = rhouR
    w[2, Nx - 1] = ER


@njit(cache=True, fastmath=True)
def Precompute_Fluid_Fields(w, rho, u, p, Nx, gm1):
    for i in range(Nx):
        rho_i = w[0, i]
        mom_i = w[1, i]
        E_i = w[2, i]

        rho[i] = rho_i
        u[i] = mom_i / rho_i
        p[i] = gm1 * (E_i - 0.5 * mom_i * mom_i / rho_i)


@njit(cache=True, fastmath=True)
def Flux_Calculations(w, rho, u, p, Flux_R_c, Flux_L_c, Nx, gamma):
    for i in range(1, Nx - 1):
        # Center state
        rhoC = rho[i]
        uC = u[i]
        pC = p[i]
        EC = w[2, i]

        # Right state
        rhoR = rho[i + 1]
        uR = u[i + 1]
        pR = p[i + 1]
        ER = w[2, i + 1]

        # Left state
        rhoL = rho[i - 1]
        uL = u[i - 1]
        pL = p[i - 1]
        EL = w[2, i - 1]

        cC = math.sqrt(gamma * pC / rhoC)
        cR = math.sqrt(gamma * pR / rhoR)
        cL = math.sqrt(gamma * pL / rhoL)

        smaxR = max(abs(uC) + cC, abs(uR) + cR)
        smaxL = max(abs(uL) + cL, abs(uC) + cC)

        # Central flux
        FC0 = rhoC * uC
        FC1 = rhoC * uC * uC + pC
        FC2 = uC * (EC + pC)

        # Right flux
        FR0 = rhoR * uR
        FR1 = rhoR * uR * uR + pR
        FR2 = uR * (ER + pR)

        # Left flux
        FL0 = rhoL * uL
        FL1 = rhoL * uL * uL + pL
        FL2 = uL * (EL + pL)

        Flux_R_c[0, i] = 0.5 * (FC0 + FR0) - 0.5 * smaxR * (w[0, i + 1] - w[0, i])
        Flux_R_c[1, i] = 0.5 * (FC1 + FR1) - 0.5 * smaxR * (w[1, i + 1] - w[1, i])
        Flux_R_c[2, i] = 0.5 * (FC2 + FR2) - 0.5 * smaxR * (w[2, i + 1] - w[2, i])

        Flux_L_c[0, i] = 0.5 * (FL0 + FC0) - 0.5 * smaxL * (w[0, i] - w[0, i - 1])
        Flux_L_c[1, i] = 0.5 * (FL1 + FC1) - 0.5 * smaxL * (w[1, i] - w[1, i - 1])
        Flux_L_c[2, i] = 0.5 * (FL2 + FC2) - 0.5 * smaxL * (w[2, i] - w[2, i - 1])


@njit(cache=True, fastmath=True)
def Update_W_States(w, w_new, Flux_R_c, Flux_L_c, Nx, dt_dx):
    for i in range(1, Nx - 1):
        w_new[0, i] = w[0, i] - dt_dx * (Flux_R_c[0, i] - Flux_L_c[0, i])
        w_new[1, i] = w[1, i] - dt_dx * (Flux_R_c[1, i] - Flux_L_c[1, i])
        w_new[2, i] = w[2, i] - dt_dx * (Flux_R_c[2, i] - Flux_L_c[2, i])


@njit(cache=True, fastmath=True)
def Run_Solver(w, w_new, rho, u, p, Flux_R_c, Flux_L_c, Nx, Nt_chunk,
               rhoL, rhouL, EL, rhoR, rhouR, ER, gamma, gm1, dt_dx):
    for _ in range(Nt_chunk):
        w_new[:, :] = w[:, :]

        Boundary_Conditions(w, Nx, rhoL, rhouL, EL, rhoR, rhouR, ER)
        Precompute_Fluid_Fields(w, rho, u, p, Nx, gm1)
        Flux_Calculations(w, rho, u, p, Flux_R_c, Flux_L_c, Nx, gamma)
        Update_W_States(w, w_new, Flux_R_c, Flux_L_c, Nx, dt_dx)

        Boundary_Conditions(w_new, Nx, rhoL, rhouL, EL, rhoR, rhouR, ER)
        w, w_new = w_new, w

    return w, w_new


plt.figure(1)
plt.figure(2)
plt.figure(3)

for Nx in Nx_list:
    dx = (xR - xL) / (Nx - 1)
    cL = math.sqrt(gamma * pL / rhoL)
    cR = math.sqrt(gamma * pR / rhoR)
    wave_speed = max(abs(uL) + cL, abs(uR) + cR)

    CFL_target = 0.2
    dt = CFL_target * dx / wave_speed
    Nt = int(T_final / dt)
    if Nt < 1:
        Nt = 1
    dt = T_final / Nt
    dt_dx = dt / dx
    CFL_actual = dt / dx

    X = np.linspace(xL, xR, Nx)

    w = np.zeros((3, Nx), dtype=np.float64)
    w_new = np.zeros_like(w)
    Flux_R_c = np.zeros_like(w)
    Flux_L_c = np.zeros_like(w)
    rho = np.zeros(Nx, dtype=np.float64)
    u = np.zeros(Nx, dtype=np.float64)
    p = np.zeros(Nx, dtype=np.float64)

    Initial_Conditions(w, Nx, rhoL, rhouL, EL, rhoR, rhouR, ER)
    Boundary_Conditions(w, Nx, rhoL, rhouL, EL, rhoR, rhouR, ER)

    start_time = time.perf_counter()
    step = 0

    while step < Nt:
        print_steps = min(Time_Print, Nt - step)

        w, w_new = Run_Solver(
            w, w_new, rho, u, p, Flux_R_c, Flux_L_c, Nx, print_steps,
            rhoL, rhouL, EL, rhoR, rhouR, ER, gamma, gm1, dt_dx
        )

        step += print_steps

        if step % Time_Print == 0 or step == Nt:
            Precompute_Fluid_Fields(w, rho, u, p, Nx, gm1)

            elapsed = time.perf_counter() - start_time
            avg_time_per_step = elapsed / step
            steps_remaining = Nt - step
            eta_seconds = avg_time_per_step * steps_remaining

            elapsed_sec = int(elapsed)
            eta_sec = int(eta_seconds)

            print(f"[Nx = {Nx}] step {step}/{Nt}  t = {step * dt:.6f}")
            print(f"rho min = {np.min(rho):.6e}, rho max = {np.max(rho):.6e}")
            print(f"p   min = {np.min(p):.6e}, p   max = {np.max(p):.6e}")
            print(f"elapsed = {elapsed_sec // 3600}h {(elapsed_sec % 3600) // 60}m {elapsed_sec % 60}s")
            print(f"ETA     = {eta_sec // 3600}h {(eta_sec % 3600) // 60}m {eta_sec % 60}s")
            print()

    Precompute_Fluid_Fields(w, rho, u, p, Nx, gm1)

    plt.figure(1)
    plt.plot(X, rho, label=f'N = {Nx}, CFL = {CFL_actual:.4f}')

    plt.figure(2)
    plt.plot(X, u, label=f'N = {Nx}, CFL = {CFL_actual:.4f}')

    plt.figure(3)
    plt.plot(X, p, label=f'N = {Nx}, CFL = {CFL_actual:.4f}')

plt.figure(1)
plt.title(f'Density @ t = {T_final}')
plt.xlabel('Position')
plt.ylabel('Density')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(save_dir, f'density_t{T_final}.png'), dpi=300)

plt.figure(2)
plt.title(f'Velocity @ t = {T_final}')
plt.xlabel('Position')
plt.ylabel('Velocity')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(save_dir, f'velocity_t{T_final}.png'), dpi=300)

plt.figure(3)
plt.title(f'Pressure @ t = {T_final}')
plt.xlabel('Position')
plt.ylabel('Pressure')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(save_dir, f'pressure_t{T_final}.png'), dpi=300)

plt.show()
