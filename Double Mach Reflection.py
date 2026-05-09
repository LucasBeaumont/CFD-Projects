import numpy as np
import math
import matplotlib.pyplot as plt
import time
import os

save_dir = r"C:\Users\lucas\Desktop\AERO 455\Final Project\Question 3\Figures Double Mach Reflection"
os.makedirs(save_dir, exist_ok=True)

# Supersonic Forward Facing Step

# Domain & Time
Lx = 4
Ly = 8
Start_Shock_X, Start_Shock_Y = 1 / 6, 0
End_Shock_X, End_Shock_Y = Lx, Ly
theta = 60
slope = math.tan(math.radians(theta))
T_final = 0

# Initial Conditions
rho0R, u0R, v0R, p0R = 1.4, 0, 0.0, 1.0
rho0L, u0L, v0L, p0L = 8, 8.25 * math.cos(math.radians(theta)), -8.25 * math.sin(math.radians(theta)), 116.5
gamma = 1.4
gm1 = gamma - 1

rhou0R = rho0R * u0R
rhov0R = rho0R * v0R
E0R = (p0R / (gm1)) + 0.5 * rho0R * (u0R**2 + v0R**2)

rhou0L = rho0L * u0L
rhov0L = rho0L * v0L
E0L = (p0L / (gm1)) + 0.5 * rho0L * (u0L**2 + v0L**2)


# Grid & Time Spacing
# Nx = 400, 800, 1600, 3200 and Ny = 800, 1600, 3200, 6400
Nx, Ny = 3200, 6400
dx = Lx / (Nx)
dy = Ly / (Ny)
Shock_Line_X_start = int(Start_Shock_X * (Nx) / Lx)
Grid_Domain = np.zeros((Nx, Ny))
yc = np.zeros(Ny)
xc = np.zeros(Nx)
w = np.zeros((4, Nx, Ny))
w_new = np.zeros_like(w)

# CFL and Time Stepping
CFL = 0.2
c0L  = math.sqrt(gamma * p0L / rho0L)
c0R  = math.sqrt(gamma * p0R / rho0R)
wave_speed = max(abs(u0L) + c0L, abs(u0R) + c0R)
dt  = CFL * min(dx, dy) / wave_speed
Nt = int(T_final / dt)
# dt  = T_final / Nt
dt_dx = dt / dx
dt_dy = dt / dy
Time_Print = 10
start_time = time.perf_counter()

# Flux Arrays
Flux_L_c = np.zeros((4, Nx, Ny))
Flux_R_c = np.zeros((4, Nx, Ny))
Flux_B_c = np.zeros((4, Nx, Ny))
Flux_T_c = np.zeros((4, Nx, Ny))

u = np.zeros((Nx, Ny), dtype=np.float64)
v = np.zeros((Nx, Ny), dtype=np.float64)
p = np.zeros((Nx, Ny), dtype=np.float64)

def Build_Domain(Grid_Domain, Nx, Ny):
    for j in range(Ny):
        for i in range(Nx):
            if j == 0: # Bottom wall
                Grid_Domain[i, j] = 0
            else: # Fluid Region
                Grid_Domain[i, j] = 1

def Compute_cell_Center(yc, xc, Ny, Nx, dy, dx):
    for j in range(Ny):
        yc[j] = (j + 0.5) * dy
    for i in range(Nx):
        xc[i] = (i + 0.5) * dx

def Initial_Conditions(slope, Start_Shock_X, xc, yc, w, Nx, Ny, rho0R, rhou0R, rhov0R, E0R, rho0L, rhou0L, rhov0L, E0L):
    for j in range(Ny):
        for i in range(Nx):
            if (yc[j] + slope * (Start_Shock_X - xc[i]) < 0):
                w[0, i, j] = rho0R
                w[1, i, j] = rhou0R
                w[2, i, j] = rhov0R
                w[3, i, j] = E0R
            else:
                w[0, i, j] = rho0L
                w[1, i, j] = rhou0L
                w[2, i, j] = rhov0L
                w[3, i, j] = E0L

def Inlet_Conditions_Left(w, Grid_Domain, Ny, rho0L, rhou0L, rhov0L, E0L):
    for j in range(1, Ny - 1):
        if Grid_Domain[0, j] == 1:
            w[0, 0, j] = rho0L
            w[1, 0, j] = rhou0L
            w[2, 0, j] = rhov0L
            w[3, 0, j] = E0L

def Inlet_Conditions_Top(w, Grid_Domain, Nx, Ny, rho0L, rhou0L, rhov0L, E0L):
    for i in range(1, Nx - 1):
        if Grid_Domain[i, Nx - 1] == 1:
            w[0, Nx - 1, Ny - 1] = rho0L
            w[1, Nx - 1, Ny - 1] = rhou0L
            w[2, Nx - 1, Ny - 1] = rhov0L
            w[3, Nx - 1, Ny - 1] = E0L

def Outlet_Conditions(w, Grid_Domain, Ny, Nx):
    for j in range(1, Ny - 1):
        if Grid_Domain[Nx - 1, j] == 1:
            w[0, Nx - 1, j] = w[0, Nx - 2, j]
            w[1, Nx - 1, j] = w[1, Nx - 2, j]
            w[2, Nx - 1, j] = w[2, Nx - 2, j]
            w[3, Nx - 1, j] = w[3, Nx - 2, j]

def Precompute_Fluid_Fields(w, Grid_Domain, Nx, Ny, u, v, p, gm1):
    for j in range(Ny):
        for i in range(Nx):
            if Grid_Domain[i, j] == 1:
                u[i, j] = w[1, i, j] / w[0, i, j]
                v[i, j] = w[2, i, j] / w[0, i, j]
                p[i, j] = gm1 * (w[3, i, j] - 0.5 * w[0, i, j] * (u[i, j]**2 + v[i, j]**2))

            else:
                u[i, j] = 0
                v[i, j] = 0
                p[i, j] = 0

def Flux_Calculations(w, u, v, p, Flux_R_c, Flux_L_c, Flux_T_c, Flux_B_c, Grid_Domain, Nx, Ny, gamma): 
    for j in range(1, Ny - 1):
        for i in range(1, Nx - 1):
            if Grid_Domain[i, j] != 1:
                continue
            # Central Points
            rhoC = w[0, i, j]
            uC = u[i, j]
            vC = v[i, j]
            pC = p[i, j]
            EC = w[3, i, j]

            if Grid_Domain[i + 1, j] == 1:
                # Right Points
                rhoR = w[0, i + 1, j]
                uR = u[i + 1, j]
                vR = v[i + 1, j]
                pR = p[i + 1, j]
                ER = w[3, i + 1, j]
            
            else:
                # Ghost Point Right
                rhoR = rhoC
                uR = - uC
                vR = vC
                pR = pC
                ER = EC
            
            if Grid_Domain[i - 1, j] == 1:
                # Left Points
                rhoL = w[0, i - 1, j]
                uL = u[i - 1, j]
                vL = v[i - 1, j]
                pL = p[i - 1, j]
                EL = w[3, i - 1, j]
            
            else:
                # Ghost Point Left
                rhoL = rhoC
                uL = - uC
                vL = vC
                pL = pC
                EL = EC

            if Grid_Domain[i, j + 1] == 1:
                # Top Points
                rhoT = w[0, i, j + 1]
                uT = u[i, j + 1]
                vT = v[i, j + 1]
                pT = p[i, j + 1]
                ET = w[3, i, j + 1]
            
            else:
                # Ghost Point Top
                rhoT = rhoC
                uT = uC
                vT = - vC
                pT = pC
                ET = EC

            if Grid_Domain[i, j - 1] == 1:
                # Bottom Points
                rhoB = w[0, i, j - 1]
                uB = u[i, j - 1]
                vB = v[i, j - 1]
                pB = p[i, j - 1]
                EB = w[3, i, j - 1]
            
            else:
                # Ghost Point Bottom
                rhoB = rhoC
                uB = uC
                vB = - vC
                pB = pC
                EB = EC

            # Local Speed of Sound
            cC = np.sqrt(gamma * pC / rhoC)
            cR = np.sqrt(gamma * pR / rhoR)
            cL = np.sqrt(gamma * pL / rhoL)
            cT = np.sqrt(gamma * pT / rhoT)
            cB = np.sqrt(gamma * pB / rhoB)

            # Local Wave Speeds
            smaxR = max(abs(uR) + cR, abs(uC) + cC)
            smaxL = max(abs(uL) + cL, abs(uC) + cC)
            smaxT = max(abs(vT) + cT, abs(vC) + cC)
            smaxB = max(abs(vB) + cB, abs(vC) + cC)

            # Compute Central Flux F
            FC0 = rhoC * uC
            FC1 = rhoC * uC**2 + pC
            FC2 = rhoC * uC * vC
            FC3 = uC * (EC + pC)

            # Compute Right Flux
            FR0 = rhoR * uR
            FR1 = rhoR * uR**2 + pR
            FR2 = rhoR * uR * vR
            FR3 = uR * (ER + pR)

            # Compute Left Flux F
            FL0 = rhoL * uL
            FL1 = rhoL * uL**2 + pL
            FL2 = rhoL * uL * vL
            FL3 = uL * (EL + pL)

            # Compute Central Flux G
            GC0 = rhoC * vC
            GC1 = rhoC * uC * vC
            GC2 = rhoC * vC**2 + pC
            GC3 = vC * (EC + pC)

            # Compute Top Flux G
            GT0 = rhoT * vT
            GT1 = rhoT * uT * vT
            GT2 = rhoT * vT**2 + pT 
            GT3 = vT * (ET + pT)

            # Compute Bottom Flux G
            GB0 = rhoB * vB
            GB1 = rhoB * uB * vB
            GB2 = rhoB * vB**2 + pB
            GB3 = vB * (EB + pB)

            Flux_R_c[0, i, j] = 0.5 * (FC0 + FR0) - 0.5 * smaxR * (rhoR - rhoC)
            Flux_R_c[1, i, j] = 0.5 * (FC1 + FR1) - 0.5 * smaxR * (rhoR * uR - rhoC * uC)
            Flux_R_c[2, i, j] = 0.5 * (FC2 + FR2) - 0.5 * smaxR * (rhoR * vR - rhoC * vC)
            Flux_R_c[3, i, j] = 0.5 * (FC3 + FR3) - 0.5 * smaxR * (ER - EC) 

            Flux_L_c[0, i, j] = 0.5 * (FC0 + FL0) - 0.5 * smaxL * (rhoC - rhoL)
            Flux_L_c[1, i, j] = 0.5 * (FC1 + FL1) - 0.5 * smaxL * (rhoC * uC - rhoL * uL)
            Flux_L_c[2, i, j] = 0.5 * (FC2 + FL2) - 0.5 * smaxL * (rhoC * vC - rhoL * vL)
            Flux_L_c[3, i, j] = 0.5 * (FC3 + FL3) - 0.5 * smaxL * (EC - EL)

            Flux_T_c[0, i, j] = 0.5 * (GC0 + GT0) - 0.5 * smaxT * (rhoT - rhoC)
            Flux_T_c[1, i, j] = 0.5 * (GC1 + GT1) - 0.5 * smaxT * (rhoT * uT - rhoC * uC)
            Flux_T_c[2, i, j] = 0.5 * (GC2 + GT2) - 0.5 * smaxT * (rhoT * vT - rhoC * vC)
            Flux_T_c[3, i, j] = 0.5 * (GC3 + GT3) - 0.5 * smaxT * (ET - EC)  

            Flux_B_c[0, i, j] = 0.5 * (GC0 + GB0) - 0.5 * smaxB * (rhoC - rhoB)
            Flux_B_c[1, i, j] = 0.5 * (GC1 + GB1) - 0.5 * smaxB * (rhoC * uC - rhoB * uB)
            Flux_B_c[2, i, j] = 0.5 * (GC2 + GB2) - 0.5 * smaxB * (rhoC * vC - rhoB * vB)
            Flux_B_c[3, i, j] = 0.5 * (GC3 + GB3) - 0.5 * smaxB * (EC - EB)

def Update_W_States(w, w_new, Flux_R_c, Flux_L_c, Flux_T_c, Flux_B_c, Grid_Domain, Nx, Ny, dt_dx, dt_dy):
    for j in range(1, Ny - 1):
        for i in range(1, Nx - 1):
            if Grid_Domain[i, j] == 1:
                w_new[:, i, j] = (w[:, i, j] - dt_dx * (Flux_R_c[:, i, j] - Flux_L_c[:, i, j]) - dt_dy * (Flux_T_c[:, i, j] - Flux_B_c[:, i, j]))

Build_Domain(Grid_Domain, Nx, Ny)

Compute_cell_Center(yc, xc, Ny, Nx, dy, dx)

Initial_Conditions(slope, Start_Shock_X, xc, yc, w, Nx, Ny, rho0R, rhou0R, rhov0R, E0R, rho0L, rhou0L, rhov0L, E0L)

Inlet_Conditions_Left(w, Grid_Domain, Ny, rho0L, rhou0L, rhov0L, E0L)

Inlet_Conditions_Top(w, Grid_Domain, Nx, Ny, rho0L, rhou0L, rhov0L, E0L)

Outlet_Conditions(w, Grid_Domain, Ny, Nx)

for t in range(Nt):

    w_new[:, :, :] = w[:, :, :]

    Inlet_Conditions_Left(w, Grid_Domain, Ny, rho0L, rhou0L, rhov0L, E0L)
    Inlet_Conditions_Top(w, Grid_Domain, Nx, Ny, rho0L, rhou0L, rhov0L, E0L)
    Outlet_Conditions(w, Grid_Domain, Ny, Nx)

    Precompute_Fluid_Fields(w, Grid_Domain, Nx, Ny, u, v, p, gm1)
    Flux_Calculations(w, u, v, p, Flux_R_c, Flux_L_c, Flux_T_c, Flux_B_c, Grid_Domain, Nx, Ny, gamma)

    Update_W_States(w, w_new, Flux_R_c, Flux_L_c, Flux_T_c, Flux_B_c, Grid_Domain, Nx, Ny, dt_dx, dt_dy)

    Inlet_Conditions_Left(w_new, Grid_Domain, Ny, rho0L, rhou0L, rhov0L, E0L)
    Inlet_Conditions_Top(w_new, Grid_Domain, Nx, Ny, rho0L, rhou0L, rhov0L, E0L)
    Outlet_Conditions(w_new, Grid_Domain, Ny, Nx)

    w, w_new = w_new, w

    # print time and rho and p
    if t % Time_Print == 0:
        elapsed = time.perf_counter() - start_time
        steps_done = t + 1
        steps_remaining = Nt - steps_done
        avg_time_per_step = elapsed / steps_done


        eta_seconds = avg_time_per_step * steps_remaining
        eta_minutes = eta_seconds / 60
        eta_hours = eta_minutes / 60

        print(f"[Nx = {Nx}, Ny = {Ny}] step {t}/{Nt}  t = {t*dt:.4f}") 
        print(f"rho min = {np.min(w[0])}, rho max = {np.max(w[0])}")
        print(f"p min = {np.min(p)}, p max = {np.max(p)}")
        print(f"elapsed = {elapsed:.2f} seconds  elapsed = {elapsed/60:.2f} min")  
        print(f"ETA = {eta_seconds:.2f} seconds  ETA = {eta_minutes:.2f} min  ETA = {eta_hours:.2f} hours")
        print("\n")


u = np.zeros((Nx, Ny), dtype=np.float64)
v = np.zeros((Nx, Ny), dtype=np.float64)
p = np.zeros((Nx, Ny), dtype=np.float64)

# PLotting
Precompute_Fluid_Fields(w, Grid_Domain, Nx, Ny, u, v, p, gm1)

# Only mask the wall row j=0
mask = np.ones((Nx, Ny), dtype=bool)
mask[:, 0] = False

rho_plot = np.where(mask, w[0], np.nan)
p_plot = np.where(mask, p, np.nan)
Vmag_plot = np.where(mask, np.sqrt(u*u + v*v), np.nan)

# crop to y = 2
jmax_plot = int(2.0 / dy)

Grid_Domain_plot_crop = Grid_Domain[:, :jmax_plot]
rho_plot_crop = rho_plot[:, :jmax_plot]
p_plot_crop = p_plot[:, :jmax_plot]
Vmag_plot_crop = Vmag_plot[:, :jmax_plot]

# Define colors for Grid Domain
colors = [
    'black',   # 0 SOLID
    'white',   # 1 FLUID
]
# Grid Domain
plt.figure(1)
plt.imshow(Grid_Domain_plot_crop.T, cmap='gray', extent=[0, Lx, 0, Ly], origin='lower', aspect='auto')
cbar = plt.colorbar(ticks=range(len(colors)))
cbar.ax.set_yticklabels(['SOLID', 'FLUID'])
plt.title('Grid Domain')
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.savefig(os.path.join(save_dir, f"grid_domain_t{T_final}_Nx{Nx}_Ny{Ny}.png"), dpi=300)

# Density
plt.figure(2)
plt.imshow(rho_plot_crop.T, cmap='afmhot', extent=[0, Lx, 0, Ly], origin='lower', aspect='auto')
plt.colorbar()
plt.title(f"Density @ t = {T_final}, Nx = {Nx}, Ny = {Ny}")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.savefig(os.path.join(save_dir, f"density_t{T_final}_Nx{Nx}_Ny{Ny}.png"), dpi=300)

# Pressure
plt.figure(3)
plt.imshow(p_plot_crop.T, cmap='plasma', extent=[0, Lx, 0, Ly], origin='lower', aspect='auto')
plt.colorbar()
plt.title(f"Pressure @ t = {T_final}, Nx = {Nx}, Ny = {Ny}")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.savefig(os.path.join(save_dir, f"pressure_t{T_final}_Nx{Nx}_Ny{Ny}.png"), dpi=300)

# Velocity magnitude
plt.figure(4)
plt.imshow(Vmag_plot_crop.T, cmap='viridis', extent=[0, Lx, 0, Ly], origin='lower', aspect='auto')
plt.colorbar()
plt.title(f"Velocity Magnitude @ t = {T_final}, Nx = {Nx}, Ny = {Ny}")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.savefig(os.path.join(save_dir, f"velocity_magnitude_t{T_final}_Nx{Nx}_Ny{Ny}.png"), dpi=300)

plt.show()



