"""phase-field solver for ice melting.
The default case is a sessile ice cap with trapped air bubbles.
Edit the settings below and run python phase-field_melting.py.
NumPy is required. Numba is optional and accelerates the grid calculations.
Lengths, times and temperatures in the solver are in m, s and K.
"""
from __future__ import annotations

import os
import time

import numpy as np

try:
    from numba import config, njit, prange, set_num_threads
except ImportError:
    numba_available = False
else:
    numba_available = True


# Case settings
lx = 6.0e-3
ly = 4.0e-3
nx_cells = 300
ny_cells = 200
dx_grid = lx / nx_cells
dy_grid = ly / ny_cells

dt_step = 2.5e-7
n_steps = 100000
print_every = 10000
save_state_every = 10000
finite_check_every = 20000
numba_num_threads = 1
output_dir = os.environ.get(
    "SIM_OUTPUT_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "melting_output"),
)

t_melt = 273.0
t_ice_initial = t_melt - 1.0
t_hot_initial = t_melt + 40.0
t_bottom_wall = t_melt + 40.0
top_thermal_bc = "adiabatic"  # "adiabatic" or "fixed"
t_top_wall = t_melt + 40.0   # Used with "fixed".
if top_thermal_bc not in ("adiabatic", "fixed"):
    raise ValueError('top_thermal_bc must be "adiabatic" or "fixed"')
top_fixed_temperature_bc = (top_thermal_bc == "fixed")

# Sessile circular cap and gas cavities. Each entry is (x, y, radius) in m.
# Set bubble_specs = [] for an ice cap without trapped air.
droplet_xc = 0.5 * lx
droplet_radius = 1.50e-3
cut_fraction = 0.80
droplet_yc = (1.0 - cut_fraction) * droplet_radius
bubble_specs = [
    (2.00e-3, 0.30e-3, 0.12e-3),
    (3.00e-3, 0.30e-3, 0.12e-3),
    (4.00e-3, 0.30e-3, 0.12e-3),
    (2.50e-3, 1.00e-3, 0.15e-3),
    (3.50e-3, 1.00e-3, 0.15e-3),
]

# Equilibrium bottom-wall angle, measured through the liquid.
contact_angle_deg = 120.0
enable_contact_angle_relaxation = True
contact_angle_relaxation_time = 0.2  # s
contact_angle_initial_deg = None    # None infers the angle from the cap.
if not 0.0 < contact_angle_deg < 180.0:
    raise ValueError("contact_angle_deg must be between 0 and 180 degrees")
if contact_angle_initial_deg is None:
    cos_theta_initial = np.clip(-droplet_yc / droplet_radius, -1.0, 1.0)
    contact_angle_initial_deg = float(np.degrees(np.arccos(cos_theta_initial)))
if not 0.0 < contact_angle_initial_deg < 180.0:
    raise ValueError("contact_angle_initial_deg must be between 0 and 180 degrees")
if enable_contact_angle_relaxation and contact_angle_relaxation_time <= 0.0:
    raise ValueError("contact_angle_relaxation_time must be positive when relaxation is enabled")

# "rigid" fits translation and rotation after the pressure correction.
# The comparison cases use fixed-solid velocity damping ("damped") or
# the pressure-corrected velocity alone ("fluid").
ice_velocity_treatment = "rigid"

# Material properties and phase-field parameters
gravity_x = 0.0
gravity_y = -9.8
rho_air_value = 1.0
rho_water_value = 1000.0
rho_ice_value = 900.0

mu_air_value = 1.6e-5
mu_water_value = 1.0e-3
mu_ice_value = mu_water_value

k_air_value = 0.0209
k_water_value = 0.5918
k_ice_value = 2.25

cp_air_value = 1000.0
cp_water_value = 4200.0
cp_ice_value = 2018.0

m_c = 2.00e-3 * 2377.5
sigma_c = 3.17e-2
xi_c_value = 4.00e-5

m_phi = 2.50e-11 / 100.0
sigma_phi_value = 7.28e-2
xi_phi_value = 4.00e-5

latent_vol_value = 3.34e8
w_a = 3.0 * sigma_c / xi_c_value

# Cell-centre coordinates and pressure eigenvalues for the periodic x direction
x = (np.arange(nx_cells) + 0.5) * dx_grid
y = (np.arange(ny_cells) + 0.5) * dy_grid
x_grid, y_grid = np.meshgrid(x, y)

pressure_nmodes = nx_cells // 2 + 1
_pressure_mode_index = np.arange(pressure_nmodes, dtype=float)
pressure_lambda_x = (
    -4.0 * np.sin(np.pi * _pressure_mode_index / nx_cells)**2 / dx_grid**2
)
pressure_ay = 1.0 / dy_grid**2

# Numba kernels

if numba_available:
    @njit(parallel=True, cache=True)
    def _update_ch_first_step_numba(phi, c, u, v, dx, dy, dt,
                              mobility, sigma_phi, xi_phi,
                              contact_angle_deg):
        ny, nx = phi.shape
        mu_old = np.empty_like(phi)
        r_phi = np.empty_like(phi)
        phi_new = np.empty_like(phi)
        mu_new = np.empty_like(phi)
        idx2 = 1.0 / (dx * dx)
        idy2 = 1.0 / (dy * dy)
        xi2 = xi_phi * xi_phi
        pref = -3.0 * sigma_phi / (2.0 * np.sqrt(2.0) * xi_phi)
        cos_theta = np.cos(contact_angle_deg * np.pi / 180.0)

        # mu(phi^n)
        for j in prange(ny):
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1
                lapx = (phi[j, ip] - 2.0 * phi[j, i] + phi[j, im]) * idx2
                if j == 0:
                    # Geometric wetting condition at the bottom wall:
                    # dphi/dy = -cos(theta)*(1-phi^2)/(sqrt(2)*xi_phi),
                    # where theta is measured through the liquid.
                    ph_wall = phi[0, i]
                    liquid_gate = 1.0 + c[0, i]
                    if liquid_gate < 0.0:
                        liquid_gate = 0.0
                    elif liquid_gate > 1.0:
                        liquid_gate = 1.0
                    dphi_dy_wall = (
                        -liquid_gate * cos_theta * (1.0 - ph_wall * ph_wall)
                        / (np.sqrt(2.0) * xi_phi)
                    )
                    lapy = (phi[1, i] - phi[0, i]) * idy2 - dphi_dy_wall / dy
                elif j == ny - 1:
                    lapy = (phi[ny - 2, i] - phi[ny - 1, i]) * idy2
                else:
                    lapy = (phi[j + 1, i] - 2.0 * phi[j, i] + phi[j - 1, i]) * idy2
                ph = phi[j, i]
                gp = ph * (ph * ph - 1.0)
                mu_old[j, i] = pref * (xi2 * (lapx + lapy) - gp)

        # R_phi, material-form advection, phi^(n+1)
        for j in prange(ny):
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1

                lapx = (mu_old[j, ip] - 2.0 * mu_old[j, i] + mu_old[j, im]) * idx2
                if j == 0:
                    lapy = (mu_old[1, i] - mu_old[0, i]) * idy2
                elif j == ny - 1:
                    lapy = (mu_old[ny - 2, i] - mu_old[ny - 1, i]) * idy2
                else:
                    lapy = (mu_old[j + 1, i] - 2.0 * mu_old[j, i] + mu_old[j - 1, i]) * idy2
                rp = mobility * (lapx + lapy)
                r_phi[j, i] = rp

                # div(phi*u), exactly matching divergence_scalar_flux().
                if i == nx - 1:
                    fx_r = u[j, 0] * 0.5 * (phi[j, nx - 1] + phi[j, 0])
                else:
                    fx_r = u[j, i + 1] * 0.5 * (phi[j, i] + phi[j, i + 1])
                if i == 0:
                    fx_l = u[j, 0] * 0.5 * (phi[j, nx - 1] + phi[j, 0])
                else:
                    fx_l = u[j, i] * 0.5 * (phi[j, i - 1] + phi[j, i])

                if j == ny - 1:
                    fy_t = v[ny, i] * phi[ny - 1, i]
                else:
                    fy_t = v[j + 1, i] * 0.5 * (phi[j, i] + phi[j + 1, i])
                if j == 0:
                    fy_b = 0.0
                else:
                    fy_b = v[j, i] * 0.5 * (phi[j - 1, i] + phi[j, i])

                div_flux = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy
                div_u = ((u[j, i + 1] - u[j, i]) / dx
                         + (v[j + 1, i] - v[j, i]) / dy)
                adv = div_flux - phi[j, i] * div_u
                val = phi[j, i] + dt * (-adv + rp)
                if val > 1.0:
                    val = 1.0
                elif val < -1.0:
                    val = -1.0
                phi_new[j, i] = val

        # mu(phi^(n+1)); reused directly by the capillary-force calculation.

        for j in prange(ny):
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1
                lapx = (phi_new[j, ip] - 2.0 * phi_new[j, i] + phi_new[j, im]) * idx2
                if j == 0:
                    ph_wall = phi_new[0, i]
                    liquid_gate = 1.0 + c[0, i]
                    if liquid_gate < 0.0:
                        liquid_gate = 0.0
                    elif liquid_gate > 1.0:
                        liquid_gate = 1.0
                    dphi_dy_wall = (
                        -liquid_gate * cos_theta * (1.0 - ph_wall * ph_wall)
                        / (np.sqrt(2.0) * xi_phi)
                    )
                    lapy = (phi_new[1, i] - phi_new[0, i]) * idy2 - dphi_dy_wall / dy
                elif j == ny - 1:
                    lapy = (phi_new[ny - 2, i] - phi_new[ny - 1, i]) * idy2
                else:
                    lapy = (phi_new[j + 1, i] - 2.0 * phi_new[j, i] + phi_new[j - 1, i]) * idy2
                ph = phi_new[j, i]
                gp = ph * (ph * ph - 1.0)
                mu_new[j, i] = pref * (xi2 * (lapx + lapy) - gp)

        return phi_new, mu_new, r_phi


    @njit(parallel=True, cache=True)
    def _update_ch_cached_numba(phi, c, u, v, mu_old,
                                   dx, dy, dt, mobility, sigma_phi, xi_phi,
                                   contact_angle_deg):
        """Refresh the wall row of the cached chemical potential, then advance CH.

        Only the bottom wetting condition depends on c and the prescribed angle.
        Reuse the interior and top rows from the preceding step.
        """
        ny, nx = phi.shape
        r_phi = np.empty_like(phi)
        phi_new = np.empty_like(phi)
        mu_new = np.empty_like(phi)

        idx = 1.0 / dx
        idy = 1.0 / dy
        idx2 = idx * idx
        idy2 = idy * idy
        xi2 = xi_phi * xi_phi
        sqrt2 = np.sqrt(2.0)
        pref = -3.0 * sigma_phi / (2.0 * sqrt2 * xi_phi)
        cos_theta = np.cos(contact_angle_deg * np.pi / 180.0)
        inv_sqrt2_xi = 1.0 / (sqrt2 * xi_phi)

        for i in prange(nx):
            im = nx - 1 if i == 0 else i - 1
            ip = 0 if i == nx - 1 else i + 1
            ph = phi[0, i]
            lapx = (phi[0, ip] - 2.0 * ph + phi[0, im]) * idx2
            liquid_gate = 1.0 + c[0, i]
            if liquid_gate < 0.0:
                liquid_gate = 0.0
            elif liquid_gate > 1.0:
                liquid_gate = 1.0
            dphi_dy_wall = (
                -liquid_gate * cos_theta * (1.0 - ph * ph) * inv_sqrt2_xi
            )
            lapy = (phi[1, i] - ph) * idy2 - dphi_dy_wall * idy
            gp = ph * (ph * ph - 1.0)
            mu_old[0, i] = pref * (xi2 * (lapx + lapy) - gp)

        # R_phi, material-form advection, phi^(n+1).
        for j in prange(ny):
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1

                mu0 = mu_old[j, i]
                lapx = (mu_old[j, ip] - 2.0 * mu0 + mu_old[j, im]) * idx2
                if j == 0:
                    lapy = (mu_old[1, i] - mu0) * idy2
                elif j == ny - 1:
                    lapy = (mu_old[ny - 2, i] - mu0) * idy2
                else:
                    lapy = (mu_old[j + 1, i] - 2.0 * mu0 + mu_old[j - 1, i]) * idy2
                rp = mobility * (lapx + lapy)
                r_phi[j, i] = rp

                ph = phi[j, i]
                if i == nx - 1:
                    fx_r = u[j, 0] * 0.5 * (ph + phi[j, 0])
                else:
                    fx_r = u[j, i + 1] * 0.5 * (ph + phi[j, i + 1])
                if i == 0:
                    fx_l = u[j, 0] * 0.5 * (phi[j, nx - 1] + ph)
                else:
                    fx_l = u[j, i] * 0.5 * (phi[j, i - 1] + ph)

                if j == ny - 1:
                    fy_t = v[ny, i] * ph
                else:
                    fy_t = v[j + 1, i] * 0.5 * (ph + phi[j + 1, i])
                if j == 0:
                    fy_b = 0.0
                else:
                    fy_b = v[j, i] * 0.5 * (phi[j - 1, i] + ph)

                div_flux = (fx_r - fx_l) * idx + (fy_t - fy_b) * idy
                div_u = ((u[j, i + 1] - u[j, i]) * idx
                         + (v[j + 1, i] - v[j, i]) * idy)
                adv = div_flux - ph * div_u
                val = ph + dt * (-adv + rp)
                if val > 1.0:
                    val = 1.0
                elif val < -1.0:
                    val = -1.0
                phi_new[j, i] = val

        # mu(phi^(n+1)) for the capillary force and as next step's cache.
        for j in prange(ny):
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1
                ph = phi_new[j, i]
                lapx = (phi_new[j, ip] - 2.0 * ph + phi_new[j, im]) * idx2
                if j == 0:
                    liquid_gate = 1.0 + c[0, i]
                    if liquid_gate < 0.0:
                        liquid_gate = 0.0
                    elif liquid_gate > 1.0:
                        liquid_gate = 1.0
                    dphi_dy_wall = (
                        -liquid_gate * cos_theta * (1.0 - ph * ph) * inv_sqrt2_xi
                    )
                    lapy = (phi_new[1, i] - ph) * idy2 - dphi_dy_wall * idy
                elif j == ny - 1:
                    lapy = (phi_new[ny - 2, i] - ph) * idy2
                else:
                    lapy = (phi_new[j + 1, i] - 2.0 * ph + phi_new[j - 1, i]) * idy2
                gp = ph * (ph * ph - 1.0)
                mu_new[j, i] = pref * (xi2 * (lapx + lapy) - gp)

        return phi_new, mu_new, r_phi


    @njit(parallel=True, cache=True)
    def _update_ac_numba(c, temp, u, v, dx, dy, dt,
                              mobility, xi_c, latent_vol, wa, t_melt):
        ny, nx = c.shape
        c_new = np.empty_like(c)
        r_c = np.empty_like(c)
        idx2 = 1.0 / (dx * dx)
        idy2 = 1.0 / (dy * dy)
        xi2 = xi_c * xi_c
        thermal_pref = latent_vol / wa

        for j in prange(ny):
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1
                lapx = (c[j, ip] - 2.0 * c[j, i] + c[j, im]) * idx2
                if j == 0:
                    lapy = (c[1, i] - c[0, i]) * idy2
                elif j == ny - 1:
                    lapy = (c[ny - 2, i] - c[ny - 1, i]) * idy2
                else:
                    lapy = (c[j + 1, i] - 2.0 * c[j, i] + c[j - 1, i]) * idy2

                cv = c[j, i]
                h1 = 0.5 * (cv + 1.0) * (cv + 1.0) * cv * cv
                h1p = cv * (cv + 1.0) * (2.0 * cv + 1.0)
                h2p = 30.0 * h1
                fp = h1p + thermal_pref * ((t_melt - temp[j, i]) / t_melt) * h2p
                rc = mobility * (xi2 * (lapx + lapy) - fp)
                r_c[j, i] = rc

                if i == nx - 1:
                    fx_r = u[j, 0] * 0.5 * (c[j, nx - 1] + c[j, 0])
                else:
                    fx_r = u[j, i + 1] * 0.5 * (c[j, i] + c[j, i + 1])
                if i == 0:
                    fx_l = u[j, 0] * 0.5 * (c[j, nx - 1] + c[j, 0])
                else:
                    fx_l = u[j, i] * 0.5 * (c[j, i - 1] + c[j, i])

                if j == ny - 1:
                    fy_t = v[ny, i] * c[ny - 1, i]
                else:
                    fy_t = v[j + 1, i] * 0.5 * (c[j, i] + c[j + 1, i])
                if j == 0:
                    fy_b = 0.0
                else:
                    fy_b = v[j, i] * 0.5 * (c[j - 1, i] + c[j, i])
                adv = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy

                val = cv + dt * (-adv + rc)
                if val > 0.0:
                    val = 0.0
                elif val < -1.0:
                    val = -1.0
                c_new[j, i] = val

        return c_new, r_c


    @njit(parallel=True, cache=True)
    def _phase_sources_numba(phi, c, r_phi, r_c, rho_i, rho_w):
        ny, nx = phi.shape
        ice_source = np.empty_like(phi)
        sdiv = np.empty_like(phi)
        fac = rho_i / rho_w - 1.0
        for j in prange(ny):
            for i in range(nx):
                beta = 0.5 * (1.0 + phi[j, i])
                comb = beta * r_c[j, i] + 0.5 * c[j, i] * r_phi[j, i]
                ice_source[j, i] = -comb
                sdiv[j, i] = comb * fac
        return ice_source, sdiv


    @njit(parallel=True, cache=True)
    def _material_properties_numba(phi, c,
                                   rho_air, rho_water, rho_ice,
                                   mu_air, mu_water, mu_ice,
                                   k_air, k_water, k_ice,
                                   cp_air, cp_water, cp_ice):
        """Hot-loop material properties without allocating alpha/cp output fields."""
        ny, nx = phi.shape
        rho = np.empty_like(phi)
        mu = np.empty_like(phi)
        kappa = np.empty_like(phi)
        rho_cp = np.empty_like(phi)
        for j in prange(ny):
            for i in range(nx):
                ph = phi[j, i]
                cv = c[j, i]
                aair = 0.5 * (1.0 - ph)
                awat = 0.5 * (1.0 + cv) * (1.0 + ph)
                aice = -0.5 * cv * (1.0 + ph)
                if aair < 0.0: aair = 0.0
                elif aair > 1.0: aair = 1.0
                if awat < 0.0: awat = 0.0
                elif awat > 1.0: awat = 1.0
                if aice < 0.0: aice = 0.0
                elif aice > 1.0: aice = 1.0
                rv = aair*rho_air + awat*rho_water + aice*rho_ice
                mv = aair*mu_air + awat*mu_water + aice*mu_ice
                kv = aair*k_air + awat*k_water + aice*k_ice
                cpv = aair*cp_air + awat*cp_water + aice*cp_ice
                rho[j, i] = rv
                mu[j, i] = mv
                kappa[j, i] = kv
                rho_cp[j, i] = rv * cpv
        return rho, mu, kappa, rho_cp


    @njit(parallel=True, cache=True)
    def _update_temperature_numba(temp, rho_cp, kappa, ice_source, mu, u, v,
                                       dx, dy, dt, t_bottom, t_top,
                                       top_fixed_temperature, latent_vol):
        """
        Energy kernel with the SAME discrete equation/arithmetic, but organized
        so the large interior region is branch-free and repeated array reads are
        reduced.  Boundary rows/columns are handled separately.
        """
        ny, nx = temp.shape
        out = np.empty_like(temp)
        tiny = 1.0e-30

        # --------------------------------------------------------------
        # Interior rows.  Most cells are also interior in x, so they take
        # the branch-free path below.  Only i=0 and i=nx-1 need periodic
        # wrapping logic.
        # --------------------------------------------------------------
        for j in prange(1, ny - 1):
            # ----- left periodic column i=0 -----
            i = 0
            im = nx - 1
            ip = 1
            tc = temp[j, i]
            tl = temp[j, im]
            tr = temp[j, ip]
            tb = temp[j - 1, i]
            tt = temp[j + 1, i]
            kc = kappa[j, i]

            fx_r = u[j, 1] * 0.5 * (tc + tr)
            fx_l = u[j, 0] * 0.5 * (tl + tc)
            fy_t = v[j + 1, i] * 0.5 * (tc + tt)
            fy_b = v[j, i] * 0.5 * (tb + tc)
            div_tu = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy
            div_u = ((u[j, 1] - u[j, 0]) / dx
                     + (v[j + 1, i] - v[j, i]) / dy)
            adv = div_tu - tc * div_u

            kr = 0.5 * (kc + kappa[j, 1])
            kl = 0.5 * (kappa[j, im] + kc)
            kt = 0.5 * (kc + kappa[j + 1, i])
            kb = 0.5 * (kappa[j - 1, i] + kc)
            qx_r = kr * (tr - tc) / dx
            qx_l = kl * (tc - tl) / dx
            qy_t = kt * (tt - tc) / dy
            qy_b = kb * (tc - tb) / dy
            conduction = (qx_r - qx_l) / dx + (qy_t - qy_b) / dy

            # Same center_velocity()+grad_center() arithmetic, but without
            # computing the unused local uc/vc values.
            uc_ip = 0.5 * (u[j, 2] + u[j, 1])
            uc_im = 0.5 * (u[j, im + 1] + u[j, im])
            vc_ip = 0.5 * (v[j + 1, 1] + v[j, 1])
            vc_im = 0.5 * (v[j + 1, im] + v[j, im])
            du_dx = (uc_ip - uc_im) / (2.0 * dx)
            dv_dx = (vc_ip - vc_im) / (2.0 * dx)
            uc_jp = 0.5 * (u[j + 1, 1] + u[j + 1, 0])
            uc_jm = 0.5 * (u[j - 1, 1] + u[j - 1, 0])
            vc_jp = 0.5 * (v[j + 2, 0] + v[j + 1, 0])
            vc_jm = 0.5 * (v[j, 0] + v[j - 1, 0])
            du_dy = (uc_jp - uc_jm) / (2.0 * dy)
            dv_dy = (vc_jp - vc_jm) / (2.0 * dy)
            divc = du_dx + dv_dy
            shear = du_dy + dv_dx
            visc = mu[j, i] * (2.0*du_dx*du_dx + 2.0*dv_dy*dv_dy
                    + shear*shear - (2.0/3.0)*divc*divc)
            rcp = rho_cp[j, i]
            if rcp < tiny:
                rcp = tiny
            out[j, i] = tc + dt * (
                -adv + (conduction + latent_vol*ice_source[j, i] + visc) / rcp
            )

            # ----- branch-free interior x columns -----
            for i in range(1, nx - 1):
                tc = temp[j, i]
                tl = temp[j, i - 1]
                tr = temp[j, i + 1]
                tb = temp[j - 1, i]
                tt = temp[j + 1, i]
                kc = kappa[j, i]

                fx_r = u[j, i + 1] * 0.5 * (tc + tr)
                fx_l = u[j, i] * 0.5 * (tl + tc)
                fy_t = v[j + 1, i] * 0.5 * (tc + tt)
                fy_b = v[j, i] * 0.5 * (tb + tc)
                div_tu = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy
                div_u = ((u[j, i + 1] - u[j, i]) / dx
                         + (v[j + 1, i] - v[j, i]) / dy)
                adv = div_tu - tc * div_u

                kr = 0.5 * (kc + kappa[j, i + 1])
                kl = 0.5 * (kappa[j, i - 1] + kc)
                kt = 0.5 * (kc + kappa[j + 1, i])
                kb = 0.5 * (kappa[j - 1, i] + kc)
                qx_r = kr * (tr - tc) / dx
                qx_l = kl * (tc - tl) / dx
                qy_t = kt * (tt - tc) / dy
                qy_b = kb * (tc - tb) / dy
                conduction = (qx_r - qx_l) / dx + (qy_t - qy_b) / dy

                uc_ip = 0.5 * (u[j, i + 2] + u[j, i + 1])
                uc_im = 0.5 * (u[j, i] + u[j, i - 1])
                vc_ip = 0.5 * (v[j + 1, i + 1] + v[j, i + 1])
                vc_im = 0.5 * (v[j + 1, i - 1] + v[j, i - 1])
                du_dx = (uc_ip - uc_im) / (2.0 * dx)
                dv_dx = (vc_ip - vc_im) / (2.0 * dx)
                uc_jp = 0.5 * (u[j + 1, i + 1] + u[j + 1, i])
                uc_jm = 0.5 * (u[j - 1, i + 1] + u[j - 1, i])
                vc_jp = 0.5 * (v[j + 2, i] + v[j + 1, i])
                vc_jm = 0.5 * (v[j, i] + v[j - 1, i])
                du_dy = (uc_jp - uc_jm) / (2.0 * dy)
                dv_dy = (vc_jp - vc_jm) / (2.0 * dy)
                divc = du_dx + dv_dy
                shear = du_dy + dv_dx
                visc = mu[j, i] * (2.0*du_dx*du_dx + 2.0*dv_dy*dv_dy
                        + shear*shear - (2.0/3.0)*divc*divc)

                rcp = rho_cp[j, i]
                if rcp < tiny:
                    rcp = tiny
                out[j, i] = tc + dt * (
                    -adv + (conduction + latent_vol*ice_source[j, i] + visc) / rcp
                )

            # ----- right periodic column i=nx-1 -----
            i = nx - 1
            im = nx - 2
            ip = 0
            tc = temp[j, i]
            tl = temp[j, im]
            tr = temp[j, 0]
            tb = temp[j - 1, i]
            tt = temp[j + 1, i]
            kc = kappa[j, i]

            fx_r = u[j, 0] * 0.5 * (tc + tr)
            fx_l = u[j, i] * 0.5 * (tl + tc)
            fy_t = v[j + 1, i] * 0.5 * (tc + tt)
            fy_b = v[j, i] * 0.5 * (tb + tc)
            div_tu = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy
            div_u = ((u[j, i + 1] - u[j, i]) / dx
                     + (v[j + 1, i] - v[j, i]) / dy)
            adv = div_tu - tc * div_u

            kr = 0.5 * (kc + kappa[j, 0])
            kl = 0.5 * (kappa[j, im] + kc)
            kt = 0.5 * (kc + kappa[j + 1, i])
            kb = 0.5 * (kappa[j - 1, i] + kc)
            qx_r = kr * (tr - tc) / dx
            qx_l = kl * (tc - tl) / dx
            qy_t = kt * (tt - tc) / dy
            qy_b = kb * (tc - tb) / dy
            conduction = (qx_r - qx_l) / dx + (qy_t - qy_b) / dy

            uc_ip = 0.5 * (u[j, 1] + u[j, 0])
            uc_im = 0.5 * (u[j, im + 1] + u[j, im])
            vc_ip = 0.5 * (v[j + 1, 0] + v[j, 0])
            vc_im = 0.5 * (v[j + 1, im] + v[j, im])
            du_dx = (uc_ip - uc_im) / (2.0 * dx)
            dv_dx = (vc_ip - vc_im) / (2.0 * dx)
            uc_jp = 0.5 * (u[j + 1, i + 1] + u[j + 1, i])
            uc_jm = 0.5 * (u[j - 1, i + 1] + u[j - 1, i])
            vc_jp = 0.5 * (v[j + 2, i] + v[j + 1, i])
            vc_jm = 0.5 * (v[j, i] + v[j - 1, i])
            du_dy = (uc_jp - uc_jm) / (2.0 * dy)
            dv_dy = (vc_jp - vc_jm) / (2.0 * dy)
            divc = du_dx + dv_dy
            shear = du_dy + dv_dx
            visc = mu[j, i] * (2.0*du_dx*du_dx + 2.0*dv_dy*dv_dy
                    + shear*shear - (2.0/3.0)*divc*divc)
            rcp = rho_cp[j, i]
            if rcp < tiny:
                rcp = tiny
            out[j, i] = tc + dt * (
                -adv + (conduction + latent_vol*ice_source[j, i] + visc) / rcp
            )

        # --------------------------------------------------------------
        # These rows are a tiny fraction of the domain, so clarity and exact
        # correspondence matter more than branch removal here.
        # --------------------------------------------------------------
        for jb in prange(2):
            j = 0 if jb == 0 else ny - 1
            for i in range(nx):
                im = nx - 1 if i == 0 else i - 1
                ip = 0 if i == nx - 1 else i + 1
                tc = temp[j, i]

                if i == nx - 1:
                    fx_r = u[j, 0] * 0.5 * (temp[j, nx - 1] + temp[j, 0])
                else:
                    fx_r = u[j, i + 1] * 0.5 * (temp[j, i] + temp[j, i + 1])
                if i == 0:
                    fx_l = u[j, 0] * 0.5 * (temp[j, nx - 1] + temp[j, 0])
                else:
                    fx_l = u[j, i] * 0.5 * (temp[j, i - 1] + temp[j, i])
                if j == ny - 1:
                    fy_t = v[ny, i] * temp[ny - 1, i]
                else:
                    fy_t = v[j + 1, i] * 0.5 * (temp[j, i] + temp[j + 1, i])
                if j == 0:
                    fy_b = 0.0
                else:
                    fy_b = v[j, i] * 0.5 * (temp[j - 1, i] + temp[j, i])
                div_tu = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy
                div_u = ((u[j, i + 1] - u[j, i]) / dx
                         + (v[j + 1, i] - v[j, i]) / dy)
                adv = div_tu - tc * div_u

                if i == nx - 1:
                    kr = 0.5 * (kappa[j, nx - 1] + kappa[j, 0])
                    qx_r = kr * (temp[j, 0] - temp[j, nx - 1]) / dx
                else:
                    kr = 0.5 * (kappa[j, i] + kappa[j, i + 1])
                    qx_r = kr * (temp[j, i + 1] - temp[j, i]) / dx
                if i == 0:
                    kl = 0.5 * (kappa[j, nx - 1] + kappa[j, 0])
                    qx_l = kl * (temp[j, 0] - temp[j, nx - 1]) / dx
                else:
                    kl = 0.5 * (kappa[j, i - 1] + kappa[j, i])
                    qx_l = kl * (temp[j, i] - temp[j, i - 1]) / dx
                if j == ny - 1:
                    if top_fixed_temperature:
                        qy_t = kappa[j, i] * (t_top - temp[j, i]) / (0.5 * dy)
                    else:
                        qy_t = 0.0
                else:
                    kt = 0.5 * (kappa[j, i] + kappa[j + 1, i])
                    qy_t = kt * (temp[j + 1, i] - temp[j, i]) / dy
                if j == 0:
                    qy_b = kappa[j, i] * (temp[j, i] - t_bottom) / (0.5 * dy)
                else:
                    kb = 0.5 * (kappa[j - 1, i] + kappa[j, i])
                    qy_b = kb * (temp[j, i] - temp[j - 1, i]) / dy
                conduction = (qx_r - qx_l) / dx + (qy_t - qy_b) / dy

                uc_ip = 0.5 * (u[j, ip + 1] + u[j, ip])
                uc_im = 0.5 * (u[j, im + 1] + u[j, im])
                vc_ip = 0.5 * (v[j + 1, ip] + v[j, ip])
                vc_im = 0.5 * (v[j + 1, im] + v[j, im])
                du_dx = (uc_ip - uc_im) / (2.0 * dx)
                dv_dx = (vc_ip - vc_im) / (2.0 * dx)
                du_dy = 0.0
                dv_dy = 0.0
                divc = du_dx + dv_dy
                shear = du_dy + dv_dx
                visc = mu[j, i] * (2.0*du_dx*du_dx + 2.0*dv_dy*dv_dy
                        + shear*shear - (2.0/3.0)*divc*divc)

                rcp = rho_cp[j, i]
                if rcp < tiny:
                    rcp = tiny
                out[j, i] = tc + dt * (
                    -adv + (conduction + latent_vol*ice_source[j, i] + visc) / rcp
                )
        return out


    @njit(parallel=True, cache=True)
    def _momentum_predictor_numba(rho_old, rho_new, mu, phi, c, mu_phi,
                                        u, v, dx, dy, dt, gx, gy,
                                        use_solid_damping, damping_solid_power,
                                        damping_den_power, damping_eps):
        """Evaluate the staggered momentum fluxes and advance the predictor."""
        ny, nx = rho_new.shape
        tiny = 1.0e-30
        tau_xx = np.empty((ny, nx), dtype=np.float64)
        tau_yy = np.empty((ny, nx), dtype=np.float64)
        tau_xy = np.zeros((ny + 1, nx + 1), dtype=np.float64)
        flux_x_u = np.empty((ny, nx), dtype=np.float64)
        flux_y_v = np.empty((ny, nx), dtype=np.float64)
        flux_cross = np.zeros((ny + 1, nx + 1), dtype=np.float64)
        u_star = np.empty_like(u)
        v_star = np.empty_like(v)

        # Fixed-solid velocity damping is evaluated at cell centres.
        ad_cell = np.zeros((ny, nx), dtype=np.float64)
        if use_solid_damping:
            h2 = dy * dy
            for j in prange(ny):
                for i in range(nx):
                    alpha_s = -0.5 * c[j, i] * (1.0 + phi[j, i])
                    if alpha_s < 0.0:
                        alpha_s = 0.0
                    elif alpha_s > 1.0:
                        alpha_s = 1.0
                    cd = rho_new[j, i] / dt + mu[j, i] / h2
                    ad_cell[j, i] = (
                        cd
                        * alpha_s**damping_solid_power
                        / ((1.0 - alpha_s)**damping_den_power + damping_eps)
                    )

        # Cell-centred stresses and normal momentum fluxes.
        for j in prange(ny):
            for i in range(nx):
                du_dx = (u[j, i + 1] - u[j, i]) / dx
                dv_dy = (v[j + 1, i] - v[j, i]) / dy
                divc = du_dx + dv_dy
                tau_xx[j, i] = mu[j, i] * (2.0*du_dx - (2.0/3.0)*divc)
                tau_yy[j, i] = mu[j, i] * (2.0*dv_dy - (2.0/3.0)*divc)
                uc = 0.5 * (u[j, i + 1] + u[j, i])
                vc = 0.5 * (v[j + 1, i] + v[j, i])
                flux_x_u[j, i] = rho_new[j, i] * uc * uc
                flux_y_v[j, i] = rho_new[j, i] * vc * vc

        # Interior corner shear and cross momentum flux rho*u*v.
        for j in prange(1, ny):
            for i in range(1, nx):
                rc = 0.25 * (rho_new[j-1, i-1] + rho_new[j-1, i]
                             + rho_new[j, i-1] + rho_new[j, i])
                uc = 0.5 * (u[j-1, i] + u[j, i])
                vc = 0.5 * (v[j, i-1] + v[j, i])
                flux_cross[j, i] = rc * uc * vc

                mc = 0.25 * (mu[j-1, i-1] + mu[j-1, i]
                             + mu[j, i-1] + mu[j, i])
                dv_dx = (v[j, i] - v[j, i-1]) / dx
                du_dy = (u[j, i] - u[j-1, i]) / dy
                tau_xy[j, i] = mc * (dv_dx + du_dy)

            rc = 0.25 * (rho_new[j-1, nx-1] + rho_new[j-1, 0]
                         + rho_new[j, nx-1] + rho_new[j, 0])
            uc = 0.5 * (u[j-1, 0] + u[j, 0])
            vc = 0.5 * (v[j, nx-1] + v[j, 0])
            valf = rc * uc * vc
            flux_cross[j, 0] = valf
            flux_cross[j, nx] = valf

            mc = 0.25 * (mu[j-1, nx-1] + mu[j-1, 0]
                         + mu[j, nx-1] + mu[j, 0])
            dv_dx = (v[j, 0] - v[j, nx-1]) / dx
            du_dy = (u[j, 0] - u[j-1, 0]) / dy
            valt = mc * (dv_dx + du_dy)
            tau_xy[j, 0] = valt
            tau_xy[j, nx] = valt

        # Bottom no-slip shear. Top shear remains zero.
        for i in prange(1, nx):
            mc = 0.5 * (mu[0, i-1] + mu[0, i])
            tau_xy[0, i] = mc * u[0, i] / (0.5*dy)
        mc = 0.5 * (mu[0, nx-1] + mu[0, 0])
        tau_xy[0, 0] = mc * u[0, 0] / (0.5*dy)
        tau_xy[0, nx] = tau_xy[0, 0]

        # Extrapolate the corner momentum flux to the top row.
        for i in prange(nx + 1):
            flux_cross[ny, i] = flux_cross[ny-1, i]

        # u predictor, including periodic face.
        for j in prange(ny):
            for i in range(1, nx):
                conv = ((flux_x_u[j, i] - flux_x_u[j, i-1]) / dx
                        + (flux_cross[j+1, i] - flux_cross[j, i]) / dy)
                visc = ((tau_xx[j, i] - tau_xx[j, i-1]) / dx
                        + (tau_xy[j+1, i] - tau_xy[j, i]) / dy)
                mf = 0.5 * (mu_phi[j, i] + mu_phi[j, i-1])
                surf = mf * (phi[j, i] - phi[j, i-1]) / dx
                ro = 0.5 * (rho_old[j, i] + rho_old[j, i-1])
                rn = 0.5 * (rho_new[j, i] + rho_new[j, i-1])
                if rn < tiny: rn = tiny
                src = 0.5 * (rho_new[j, i] + rho_new[j, i-1]) * gx
                if use_solid_damping:
                    adf = 0.5 * (ad_cell[j, i] + ad_cell[j, i-1])
                    denom = rn + dt * adf
                else:
                    denom = rn
                u_star[j, i] = (ro*u[j, i] + dt*(-conv + visc + surf + src)) / denom

            conv = ((flux_x_u[j, 0] - flux_x_u[j, nx-1]) / dx
                    + (flux_cross[j+1, 0] - flux_cross[j, 0]) / dy)
            visc = ((tau_xx[j, 0] - tau_xx[j, nx-1]) / dx
                    + (tau_xy[j+1, 0] - tau_xy[j, 0]) / dy)
            mf = 0.5 * (mu_phi[j, 0] + mu_phi[j, nx-1])
            surf = mf * (phi[j, 0] - phi[j, nx-1]) / dx
            ro = 0.5 * (rho_old[j, 0] + rho_old[j, nx-1])
            rn = 0.5 * (rho_new[j, 0] + rho_new[j, nx-1])
            if rn < tiny: rn = tiny
            src = 0.5 * (rho_new[j, 0] + rho_new[j, nx-1]) * gx
            if use_solid_damping:
                adf = 0.5 * (ad_cell[j, 0] + ad_cell[j, nx-1])
                denom = rn + dt * adf
            else:
                denom = rn
            up = (ro*0.5*(u[j, 0] + u[j, nx])
                  + dt*(-conv + visc + surf + src)) / denom
            u_star[j, 0] = up
            u_star[j, nx] = up

        # v predictor on interior faces.
        for j in prange(1, ny):
            for i in range(nx):
                conv = ((flux_y_v[j, i] - flux_y_v[j-1, i]) / dy
                        + (flux_cross[j, i+1] - flux_cross[j, i]) / dx)
                visc = ((tau_xy[j, i+1] - tau_xy[j, i]) / dx
                        + (tau_yy[j, i] - tau_yy[j-1, i]) / dy)
                mf = 0.5 * (mu_phi[j, i] + mu_phi[j-1, i])
                surf = mf * (phi[j, i] - phi[j-1, i]) / dy
                ro = 0.5 * (rho_old[j, i] + rho_old[j-1, i])
                rn = 0.5 * (rho_new[j, i] + rho_new[j-1, i])
                if rn < tiny: rn = tiny
                src = 0.5 * (rho_new[j, i] + rho_new[j-1, i]) * gy
                if use_solid_damping:
                    adf = 0.5 * (ad_cell[j, i] + ad_cell[j-1, i])
                    denom = rn + dt * adf
                else:
                    denom = rn
                v_star[j, i] = (ro*v[j, i] + dt*(-conv + visc + surf + src)) / denom

        for i in prange(nx):
            v_star[0, i] = 0.0
            v_star[ny, i] = v_star[ny-1, i]

        # apply_velocity_bc(): top tangential zero-gradient.
        for i in prange(nx + 1):
            u_star[ny-1, i] = u_star[ny-2, i]

        return u_star, v_star


    @njit(parallel=True, cache=True)
    def _pressure_laplacian_numba(p, dx, dy):
        ny, nx = p.shape
        out = np.empty_like(p)
        idx2 = 1.0 / (dx * dx)
        idy2 = 1.0 / (dy * dy)

        for j in prange(ny):
            for i in range(nx):
                im = i - 1
                if im < 0:
                    im = nx - 1
                ip = i + 1
                if ip == nx:
                    ip = 0

                lapx = (p[j, ip] - 2.0 * p[j, i] + p[j, im]) * idx2

                if j == 0:
                    lapy = (p[1, i] - p[0, i]) * idy2
                elif j == ny - 1:
                    lapy = (0.0 - 2.0 * p[j, i] + p[j - 1, i]) * idy2
                else:
                    lapy = (p[j + 1, i] - 2.0 * p[j, i] + p[j - 1, i]) * idy2

                out[j, i] = lapx + lapy

        return out


    @njit(parallel=True, cache=True)
    def _pressure_rhs_numba(u_star, v_star, rho, phat, s_div,
                            dx, dy, dt, rho0):
        ny, nx = rho.shape
        out = np.empty_like(rho)
        tiny = 1.0e-30

        for j in prange(ny):
            for i in range(nx):
                divu = (
                    (u_star[j, i + 1] - u_star[j, i]) / dx
                    + (v_star[j + 1, i] - v_star[j, i]) / dy
                )
                base = (divu - s_div[j, i]) / dt

                # right x-face
                if i == nx - 1:
                    ir = 0
                else:
                    ir = i + 1
                rho_r = 0.5 * (rho[j, i] + rho[j, ir])
                if rho_r < tiny:
                    rho_r = tiny
                coef_r = 1.0 - rho0 / rho_r
                fx_r = coef_r * (phat[j, ir] - phat[j, i]) / dx

                # left x-face
                if i == 0:
                    il = nx - 1
                else:
                    il = i - 1
                rho_l = 0.5 * (rho[j, il] + rho[j, i])
                if rho_l < tiny:
                    rho_l = tiny
                coef_l = 1.0 - rho0 / rho_l
                fx_l = coef_l * (phat[j, i] - phat[j, il]) / dx

                # upper y-face
                if j == ny - 1:
                    rho_t = rho[j, i]
                    if rho_t < tiny:
                        rho_t = tiny
                    coef_t = 1.0 - rho0 / rho_t
                    fy_t = coef_t * (0.0 - phat[j, i]) / dy
                else:
                    rho_t = 0.5 * (rho[j, i] + rho[j + 1, i])
                    if rho_t < tiny:
                        rho_t = tiny
                    coef_t = 1.0 - rho0 / rho_t
                    fy_t = coef_t * (phat[j + 1, i] - phat[j, i]) / dy

                # lower y-face
                if j == 0:
                    fy_b = 0.0
                else:
                    rho_b = 0.5 * (rho[j - 1, i] + rho[j, i])
                    if rho_b < tiny:
                        rho_b = tiny
                    coef_b = 1.0 - rho0 / rho_b
                    fy_b = coef_b * (phat[j, i] - phat[j - 1, i]) / dy

                split_corr = (fx_r - fx_l) / dx + (fy_t - fy_b) / dy
                out[j, i] = rho0 * base + split_corr

        return out


    @njit(parallel=True, cache=True)
    def _pressure_thomas_modes_numba(rhs_hat, lambda_x, ay):
        ny, nmodes = rhs_hat.shape
        cprime = np.zeros_like(rhs_hat)
        dprime = np.zeros_like(rhs_hat)
        p_hat = np.empty_like(rhs_hat)

        # Each Fourier mode is an independent tridiagonal solve.
        for k in prange(nmodes):
            b0 = lambda_x[k] - ay
            cprime[0, k] = ay / b0
            dprime[0, k] = rhs_hat[0, k] / b0

            bmid = lambda_x[k] - 2.0 * ay
            for j in range(1, ny):
                denom = bmid - ay * cprime[j - 1, k]
                if j < ny - 1:
                    cprime[j, k] = ay / denom
                dprime[j, k] = (
                    rhs_hat[j, k] - ay * dprime[j - 1, k]
                ) / denom

            p_hat[ny - 1, k] = dprime[ny - 1, k]
            for j in range(ny - 2, -1, -1):
                p_hat[j, k] = (
                    dprime[j, k]
                    - cprime[j, k] * p_hat[j + 1, k]
                )

        return p_hat


    @njit(parallel=True, cache=True)
    def _velocity_correction_numba(u_star, v_star, rho, p, phat,
                                   dx, dy, dt, rho0):
        ny, nx = rho.shape
        tiny = 1.0e-30
        u_new = u_star.copy()
        v_new = v_star.copy()

        for j in prange(ny):
            for i in range(1, nx):
                rf = 0.5 * (rho[j, i] + rho[j, i - 1])
                if rf < tiny:
                    rf = tiny
                invrf = 1.0 / rf
                gp = (p[j, i] - p[j, i - 1]) / dx
                gh = (phat[j, i] - phat[j, i - 1]) / dx
                u_new[j, i] = (
                    u_star[j, i]
                    - dt / rho0 * gp
                    - dt * (invrf - 1.0 / rho0) * gh
                )

            rf = 0.5 * (rho[j, 0] + rho[j, nx - 1])
            if rf < tiny:
                rf = tiny
            invrf = 1.0 / rf
            gp = (p[j, 0] - p[j, nx - 1]) / dx
            gh = (phat[j, 0] - phat[j, nx - 1]) / dx
            up = (
                0.5 * (u_star[j, 0] + u_star[j, nx])
                - dt / rho0 * gp
                - dt * (invrf - 1.0 / rho0) * gh
            )
            u_new[j, 0] = up
            u_new[j, nx] = up

        for j in prange(1, ny):
            for i in range(nx):
                rf = 0.5 * (rho[j, i] + rho[j - 1, i])
                if rf < tiny:
                    rf = tiny
                invrf = 1.0 / rf
                gp = (p[j, i] - p[j - 1, i]) / dy
                gh = (phat[j, i] - phat[j - 1, i]) / dy
                v_new[j, i] = (
                    v_star[j, i]
                    - dt / rho0 * gp
                    - dt * (invrf - 1.0 / rho0) * gh
                )

        for i in prange(nx):
            v_new[0, i] = 0.0
            rf = rho[ny - 1, i]
            if rf < tiny:
                rf = tiny
            invrf = 1.0 / rf
            gp = (0.0 - p[ny - 1, i]) / dy
            gh = (0.0 - phat[ny - 1, i]) / dy
            v_new[ny, i] = (
                v_star[ny, i]
                - dt / rho0 * gp
                - dt * (invrf - 1.0 / rho0) * gh
            )

        return u_new, v_new


    @njit(cache=True)
    def _project_rigid_velocity_numba(
        u_ns, v_ns, phi, c, rho_ice, dx, dy, lx
    ):
        """
        q=4 in-place 2-D rigid-body projection.

        Extract from the CURRENT pressure-corrected NS field:
            U_ice, V_ice, Omega_ice
        and the weighted ice centroid (x_c, y_c).

        The rigid velocity is:
            u_rigid = U_ice - Omega_ice*(y-y_c)
            v_rigid = V_ice + Omega_ice*(x-x_c)

        The same alpha_ice^4 face weight is then used to blend the NS velocity
        toward this rigid-body velocity.  No fastmath is used.
        """
        ny, nx = phi.shape
        tiny = 1.0e-12

        # --------------------------------------------------------------
        # Pass 1: weighted mass, centroid, and translational velocity.
        # Cell-centred velocity is reconstructed from staggered faces.
        # --------------------------------------------------------------
        wsum = 0.0
        xsum = 0.0
        ysum = 0.0
        usum = 0.0
        vsum = 0.0

        for j in range(ny):
            yc = (j + 0.5) * dy
            for i in range(nx):
                a = -0.5 * c[j, i] * (1.0 + phi[j, i])
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0

                a2 = a * a
                w = rho_ice * a2 * a2

                xc = (i + 0.5) * dx
                uc = 0.5 * (u_ns[j, i] + u_ns[j, i + 1])
                vc = 0.5 * (v_ns[j, i] + v_ns[j + 1, i])

                wsum += w
                xsum += w * xc
                ysum += w * yc
                usum += w * uc
                vsum += w * vc

        if wsum <= tiny:
            return 0.0, 0.0, 0.0, 0.5 * lx, 0.0

        x_ice = xsum / wsum
        y_ice = ysum / wsum
        u_ice = usum / wsum
        v_ice = vsum / wsum

        # --------------------------------------------------------------
        # Pass 2: least-squares rigid angular velocity about weighted centroid.
        #
        # Omega = sum w [rx*(v-V) - ry*(u-U)] / sum w (rx^2+ry^2)
        #
        # x is periodic; use the minimum periodic displacement from x_ice.
        # --------------------------------------------------------------
        angular_num = 0.0
        inertia = 0.0

        for j in range(ny):
            yc = (j + 0.5) * dy
            ry = yc - y_ice

            for i in range(nx):
                a = -0.5 * c[j, i] * (1.0 + phi[j, i])
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0

                a2 = a * a
                w = rho_ice * a2 * a2

                xc = (i + 0.5) * dx
                rx = xc - x_ice
                if rx > 0.5 * lx:
                    rx -= lx
                elif rx < -0.5 * lx:
                    rx += lx

                uc = 0.5 * (u_ns[j, i] + u_ns[j, i + 1])
                vc = 0.5 * (v_ns[j, i] + v_ns[j + 1, i])

                angular_num += w * (
                    rx * (vc - v_ice)
                    - ry * (uc - u_ice)
                )
                inertia += w * (rx * rx + ry * ry)

        omega_ice = angular_num / inertia if inertia > tiny else 0.0

        # --------------------------------------------------------------
        # Pass 3: horizontal staggered faces.
        # u_rigid = U_ice - Omega*(y-y_ice)
        # --------------------------------------------------------------
        for j in range(ny):
            y_face = (j + 0.5) * dy
            u_rigid = u_ice - omega_ice * (y_face - y_ice)

            for i in range(1, nx):
                al = -0.5 * c[j, i - 1] * (1.0 + phi[j, i - 1])
                ar = -0.5 * c[j, i] * (1.0 + phi[j, i])

                if al < 0.0:
                    al = 0.0
                elif al > 1.0:
                    al = 1.0
                if ar < 0.0:
                    ar = 0.0
                elif ar > 1.0:
                    ar = 1.0

                af = 0.5 * (al + ar)
                af2 = af * af
                wf = af2 * af2

                u_ns[j, i] = (
                    (1.0 - wf) * u_ns[j, i]
                    + wf * u_rigid
                )

            # Periodic duplicate x face.
            al = -0.5 * c[j, nx - 1] * (1.0 + phi[j, nx - 1])
            ar = -0.5 * c[j, 0] * (1.0 + phi[j, 0])

            if al < 0.0:
                al = 0.0
            elif al > 1.0:
                al = 1.0
            if ar < 0.0:
                ar = 0.0
            elif ar > 1.0:
                ar = 1.0

            af = 0.5 * (al + ar)
            af2 = af * af
            wf = af2 * af2

            up = (1.0 - wf) * u_ns[j, 0] + wf * u_rigid
            u_ns[j, 0] = up
            u_ns[j, nx] = up

        # --------------------------------------------------------------
        # Pass 4: vertical staggered faces.
        # v_rigid = V_ice + Omega*(x-x_ice)
        # --------------------------------------------------------------
        for i in range(nx):
            x_face = (i + 0.5) * dx
            rx = x_face - x_ice
            if rx > 0.5 * lx:
                rx -= lx
            elif rx < -0.5 * lx:
                rx += lx

            v_rigid = v_ice + omega_ice * rx

            # Bottom face
            a = -0.5 * c[0, i] * (1.0 + phi[0, i])
            if a < 0.0:
                a = 0.0
            elif a > 1.0:
                a = 1.0
            a2 = a * a
            wf = a2 * a2
            v_ns[0, i] = (
                (1.0 - wf) * v_ns[0, i]
                + wf * v_rigid
            )

            # Interior faces
            for j in range(1, ny):
                ab = -0.5 * c[j - 1, i] * (1.0 + phi[j - 1, i])
                at = -0.5 * c[j, i] * (1.0 + phi[j, i])

                if ab < 0.0:
                    ab = 0.0
                elif ab > 1.0:
                    ab = 1.0
                if at < 0.0:
                    at = 0.0
                elif at > 1.0:
                    at = 1.0

                af = 0.5 * (ab + at)
                af2 = af * af
                wf = af2 * af2

                v_ns[j, i] = (
                    (1.0 - wf) * v_ns[j, i]
                    + wf * v_rigid
                )

            # Top face
            a = -0.5 * c[ny - 1, i] * (1.0 + phi[ny - 1, i])
            if a < 0.0:
                a = 0.0
            elif a > 1.0:
                a = 1.0
            a2 = a * a
            wf = a2 * a2
            v_ns[ny, i] = (
                (1.0 - wf) * v_ns[ny, i]
                + wf * v_rigid
            )

        return u_ice, v_ice, omega_ice, x_ice, y_ice


# Staggered-grid operators and boundary conditions


def grad_center(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Second-order centre gradient: periodic x, Neumann y."""
    ax = (np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1)) / (2.0 * dx_grid)

    ay = np.empty_like(a)
    ay[1:-1, :] = (a[2:, :] - a[:-2, :]) / (2.0 * dy_grid)

    # zero-normal-gradient ghost values at bottom/top
    ay[0, :] = 0.0
    ay[-1, :] = 0.0
    return ax, ay


def laplacian(a: np.ndarray) -> np.ndarray:
    """Second-order Laplacian: periodic x, homogeneous Neumann y."""
    lap_x = (
        np.roll(a, -1, axis=1)
        - 2.0 * a
        + np.roll(a, 1, axis=1)
    ) / dx_grid**2

    lap_y = np.empty_like(a)
    lap_y[1:-1, :] = (
        a[2:, :] - 2.0 * a[1:-1, :] + a[:-2, :]
    ) / dy_grid**2

    # Neumann ghost cell equals boundary cell
    lap_y[0, :] = (a[1, :] - a[0, :]) / dy_grid**2
    lap_y[-1, :] = (a[-2, :] - a[-1, :]) / dy_grid**2

    return lap_x + lap_y


def laplacian_phi_wetting(
    phi: np.ndarray,
    c: np.ndarray,
    contact_angle_current_deg: float | None = None,
) -> np.ndarray:
    """
    Laplacian of phi with a prescribed bottom-wall contact angle.

    x: periodic
    bottom wall:
        dphi/dy = -cos(theta)*(1-phi^2)/(sqrt(2)*xi_phi)
    top: homogeneous Neumann

    theta is measured through the liquid phase (phi=+1).
    """
    lap_x = (
        np.roll(phi, -1, axis=1)
        - 2.0 * phi
        + np.roll(phi, 1, axis=1)
    ) / dx_grid**2

    lap_y = np.empty_like(phi)
    lap_y[1:-1, :] = (
        phi[2:, :] - 2.0 * phi[1:-1, :] + phi[:-2, :]
    ) / dy_grid**2

    if contact_angle_current_deg is None:
        contact_angle_current_deg = contact_angle_deg
    theta = np.deg2rad(contact_angle_current_deg)
    # Apply the prescribed wetting condition to the liquid region.
    liquid_gate = np.clip(1.0 + c[0, :], 0.0, 1.0)

    dphi_dy_wall = (
        -liquid_gate * np.cos(theta) * (1.0 - phi[0, :]**2)
        / (np.sqrt(2.0) * xi_phi_value)
    )

    # Cell centres are dy/2 above the physical wall.  Using a ghost cell:
    # (phi_0 - phi_g)/dy = dphi/dy |_wall.
    lap_y[0, :] = (
        (phi[1, :] - phi[0, :]) / dy_grid**2
        - dphi_dy_wall / dy_grid
    )

    # Top remains zero normal gradient.
    lap_y[-1, :] = (phi[-2, :] - phi[-1, :]) / dy_grid**2

    return lap_x + lap_y


def center_velocity(
    u: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    u shape = (NY, NX+1), vertical faces.
    v shape = (NY+1, NX), horizontal faces.

    x is periodic, so u[:,0] and u[:,-1] represent the same periodic face.
    """
    uc = 0.5 * (u[:, 1:] + u[:, :-1])
    vc = 0.5 * (v[1:, :] + v[:-1, :])
    return uc, vc


def divergence_faces(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Divergence of staggered velocities at cell centres."""
    return (
        (u[:, 1:] - u[:, :-1]) / dx_grid
        + (v[1:, :] - v[:-1, :]) / dy_grid
    )


def divergence_scalar_flux(
    scalar: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """
    Conservative div(scalar*u).

    x: periodic
    bottom: impermeable
    top: outlet, scalar is extrapolated from the last cell.
    """
    fx = np.zeros((ny_cells, nx_cells + 1))
    fy = np.zeros((ny_cells + 1, nx_cells))

    # x internal faces
    fx[:, 1:nx_cells] = (
        u[:, 1:nx_cells]
        * 0.5 * (scalar[:, 1:] + scalar[:, :-1])
    )

    # periodic x face
    scalar_periodic_face = 0.5 * (scalar[:, 0] + scalar[:, -1])
    fx[:, 0] = u[:, 0] * scalar_periodic_face
    fx[:, -1] = fx[:, 0]

    # y internal faces
    fy[1:ny_cells, :] = (
        v[1:ny_cells, :]
        * 0.5 * (scalar[1:, :] + scalar[:-1, :])
    )

    # bottom impermeable -> flux = 0
    fy[0, :] = 0.0

    # top outlet: zero-gradient scalar
    fy[-1, :] = v[-1, :] * scalar[-1, :]

    return (
        (fx[:, 1:] - fx[:, :-1]) / dx_grid
        + (fy[1:, :] - fy[:-1, :]) / dy_grid
    )


def diffusion_variable(kappa: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """
    div(k grad T) with:
      * periodic x;
      * constant-temperature bottom wall T=T_BOTTOM;
      * selectable top boundary:
          - TOP_THERMAL_BC == "adiabatic": zero normal heat flux;
          - TOP_THERMAL_BC == "fixed": T=T_TOP.

    The interior spatial discretisation is unchanged.
    """
    qx = np.zeros((ny_cells, nx_cells + 1))
    qy = np.zeros((ny_cells + 1, nx_cells))

    # internal x faces
    kx = 0.5 * (kappa[:, 1:] + kappa[:, :-1])
    qx[:, 1:nx_cells] = kx * (temp[:, 1:] - temp[:, :-1]) / dx_grid

    # periodic x face
    kper = 0.5 * (kappa[:, 0] + kappa[:, -1])
    qper = kper * (temp[:, 0] - temp[:, -1]) / dx_grid
    qx[:, 0] = qper
    qx[:, -1] = qper

    # internal y faces
    ky = 0.5 * (kappa[1:, :] + kappa[:-1, :])
    qy[1:ny_cells, :] = ky * (temp[1:, :] - temp[:-1, :]) / dy_grid

    # Bottom constant-temperature wall.
    qy[0, :] = (
        kappa[0, :] * (temp[0, :] - t_bottom_wall) / (0.5 * dy_grid)
    )

    # Selectable top thermal boundary.
    if top_fixed_temperature_bc:
        # Constant-temperature top boundary T=T_TOP.
        qy[-1, :] = (
            kappa[-1, :] * (t_top_wall - temp[-1, :]) / (0.5 * dy_grid)
        )
    else:
        # Adiabatic top boundary: dT/dy = 0.
        qy[-1, :] = 0.0

    return (
        (qx[:, 1:] - qx[:, :-1]) / dx_grid
        + (qy[1:, :] - qy[:-1, :]) / dy_grid
    )


def apply_velocity_bc(
    u: np.ndarray,
    v: np.ndarray,
    preserve_top_normal: bool = False,
) -> None:
    """Apply periodic x faces, a bottom wall and an open top.

    The bottom normal velocity is zero. The viscous operator imposes the
    bottom tangential no-slip condition through its wall stress. The top
    tangential velocity has zero vertical gradient. Keep the corrected top
    normal velocity when it comes from the pressure projection.
    """
    # x periodicity for u
    periodic_u = 0.5 * (u[:, 0] + u[:, -1])
    u[:, 0] = periodic_u
    u[:, -1] = periodic_u

    # bottom impermeable wall
    v[0, :] = 0.0

    # top tangential velocity: zero normal gradient
    u[-1, :] = u[-2, :]

    # top normal velocity: only extrapolate before projection
    if not preserve_top_normal:
        v[-1, :] = v[-2, :]

    # restore x periodicity after y-boundary assignments
    periodic_u = 0.5 * (u[:, 0] + u[:, -1])
    u[:, 0] = periodic_u
    u[:, -1] = periodic_u


# Phase fields and phase-change sources


def g_prime(phi: np.ndarray) -> np.ndarray:
    """G(phi)=1/4*(phi-1)^2*(phi+1)^2."""
    return phi * (phi**2 - 1.0)


def chemical_potential_phi(
    phi: np.ndarray,
    c: np.ndarray,
    contact_angle_current_deg: float | None = None,
) -> np.ndarray:
    """Cahn–Hilliard chemical potential with geometric wetting."""
    pref = -3.0 * sigma_phi_value / (2.0 * np.sqrt(2.0) * xi_phi_value)
    lap_phi = laplacian_phi_wetting(phi, c, contact_angle_current_deg)
    return pref * (xi_phi_value**2 * lap_phi - g_prime(phi))


def prescribed_contact_angle_deg(time_value: float) -> float:
    """Prescribe the wall angle by exponential relaxation of its cosine."""
    if not enable_contact_angle_relaxation:
        return float(contact_angle_deg)

    tau = contact_angle_relaxation_time
    cos_eq = np.cos(np.deg2rad(contact_angle_deg))
    cos_0 = np.cos(np.deg2rad(contact_angle_initial_deg))
    cos_t = cos_eq + (cos_0 - cos_eq) * np.exp(-max(time_value, 0.0) / tau)
    return float(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))))


def update_ch(
    phi: np.ndarray,
    c: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    contact_angle_current_deg: float | None = None,
    mu_phi_prev: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance phi by forward Euler in material-advection form.

    Return the relaxation rate for the phase-change source and the updated
    chemical potential for the capillary force.
    """
    if contact_angle_current_deg is None:
        contact_angle_current_deg = contact_angle_deg

    if numba_available:
        if mu_phi_prev is not None:
            return _update_ch_cached_numba(
                phi, c, u, v, mu_phi_prev,
                dx_grid, dy_grid, dt_step, m_phi, sigma_phi_value, xi_phi_value,
                contact_angle_current_deg,
            )
        return _update_ch_first_step_numba(
            phi, c, u, v, dx_grid, dy_grid, dt_step, m_phi, sigma_phi_value, xi_phi_value,
            contact_angle_current_deg,
        )
    mu_phi = chemical_potential_phi(phi, c, contact_angle_current_deg)

    # Material-form advection written with conservative face fluxes:
    #
    #     u.grad(phi) = div(phi*u) - phi*div(u)
    #
    # This preserves the material-form CH equation while reusing the
    # staggered face-flux treatment, including the top outlet flux.
    adv_phi = (
        divergence_scalar_flux(phi, u, v)
        - phi * divergence_faces(u, v)
    )

    r_phi = m_phi * laplacian(mu_phi)
    rhs = -adv_phi + r_phi

    phi_new = phi + dt_step * rhs

    phi_new = np.clip(phi_new, -1.0, 1.0)

    mu_new = chemical_potential_phi(phi_new, c, contact_angle_current_deg)
    return phi_new, mu_new, r_phi


def h1(c: np.ndarray) -> np.ndarray:
    return 0.5 * (c + 1.0)**2 * c**2


def h1_prime(c: np.ndarray) -> np.ndarray:
    return c * (c + 1.0) * (2.0 * c + 1.0)


def h2_prime(c: np.ndarray) -> np.ndarray:
    return 30.0 * h1(c)


def f_prime(c: np.ndarray, temp: np.ndarray) -> np.ndarray:
    """
    F'(c) = H1'(c)
            + (L/Wa)*(Tm-T)/Tm * H2'(c)
    """
    return (
        h1_prime(c)
        + (latent_vol_value / w_a)
        * ((t_melt - temp) / t_melt)
        * h2_prime(c)
    )


def update_ac(
    c: np.ndarray,
    temp: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance c by forward Euler using conservative staggered face fluxes."""
    if numba_available:
        return _update_ac_numba(
            c, temp, u, v, dx_grid, dy_grid, dt_step, m_c, xi_c_value, latent_vol_value, w_a, t_melt,
        )
    adv_c = divergence_scalar_flux(c, u, v)

    # Explicit n-level Allen--Cahn source.
    r_c = m_c * (
        xi_c_value**2 * laplacian(c)
        - f_prime(c, temp)
    )

    rhs = -adv_c + r_c

    c_new = c + dt_step * rhs

    c_new = np.clip(c_new, -1.0, 0.0)

    return c_new, r_c


def phase_change_sources(
    phi: np.ndarray,
    c: np.ndarray,
    r_phi: np.ndarray,
    r_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sources implied by the derived three-phase AC--CH formulation.

    Define beta=(1+phi)/2.  The ice-volume production rate is

        S_alpha_i = -[ beta*R_c + (c/2)*R_phi ]      [1/s],

    and the target velocity divergence caused by the water--ice density
    difference is

        S_div = div(u)
              = [ beta*R_c + (c/2)*R_phi ]
                * (rho_i/rho_w - 1)                 [1/s].

    For freezing, R_c is normally negative, so S_alpha_i>0 and, because
    rho_i<rho_w, S_div>0 (volumetric expansion).
    """
    if numba_available:
        return _phase_sources_numba(phi, c, r_phi, r_c, rho_ice_value, rho_water_value)
    beta = 0.5 * (1.0 + phi)
    phase_combination = beta * r_c + 0.5 * c * r_phi

    ice_volume_source = -phase_combination
    s_div = phase_combination * (rho_ice_value / rho_water_value - 1.0)

    return ice_volume_source, s_div


# Material properties and energy equation


def phase_fractions(phi: np.ndarray, c: np.ndarray):
    alpha_air = 0.5 * (1.0 - phi)
    alpha_water = 0.5 * (1.0 + c) * (1.0 + phi)
    alpha_ice = -0.5 * c * (1.0 + phi)

    alpha_air = np.clip(alpha_air, 0.0, 1.0)
    alpha_water = np.clip(alpha_water, 0.0, 1.0)
    alpha_ice = np.clip(alpha_ice, 0.0, 1.0)

    return alpha_air, alpha_water, alpha_ice


def material_properties(
    alpha_air, alpha_water, alpha_ice
):
    rho = (
        alpha_air * rho_air_value
        + alpha_water * rho_water_value
        + alpha_ice * rho_ice_value
    )

    mu = (
        alpha_air * mu_air_value
        + alpha_water * mu_water_value
        + alpha_ice * mu_ice_value
    )

    kappa = (
        alpha_air * k_air_value
        + alpha_water * k_water_value
        + alpha_ice * k_ice_value
    )

    cp = (
        alpha_air * cp_air_value
        + alpha_water * cp_water_value
        + alpha_ice * cp_ice_value
    )

    rho_cp = rho * cp
    return rho, mu, kappa, cp, rho_cp


def material_properties_from_phase(phi, c):
    """Material fields needed every step, without unused alpha/cp arrays."""
    if numba_available:
        return _material_properties_numba(
            phi, c,
            rho_air_value, rho_water_value, rho_ice_value,
            mu_air_value, mu_water_value, mu_ice_value,
            k_air_value, k_water_value, k_ice_value,
            cp_air_value, cp_water_value, cp_ice_value,
        )
    aa, aw, ai = phase_fractions(phi, c)
    rho, mu, kappa, cp, rho_cp = material_properties(aa, aw, ai)
    return rho, mu, kappa, rho_cp


def viscous_dissipation(
    mu: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """
    Viscous dissipation from the cell-centred stress tensor:

        Phi = mu * [
              2 (du/dx)^2
            + 2 (dv/dy)^2
            + (du/dy + dv/dx)^2
            - (2/3) (div u)^2
        ]
    """
    uc, vc = center_velocity(u, v)

    du_dx, du_dy = grad_center(uc)
    dv_dx, dv_dy = grad_center(vc)

    div_u = du_dx + dv_dy

    return mu * (
        2.0 * du_dx**2
        + 2.0 * dv_dy**2
        + (du_dy + dv_dx)**2
        - (2.0 / 3.0) * div_u**2
    )


def update_temperature(
    temp_old: np.ndarray,
    rho_cp_new: np.ndarray,
    kappa_new: np.ndarray,
    ice_volume_source: np.ndarray,
    mu_new: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """
    Direct temperature equation:

        rho*cp [ dT/dt + u.grad(T) ]
        = div(k grad T)
          + Q_latent
          + Phi

    The advective term is evaluated in the conservative staggered form

        u.grad(T) = div(T u) - T div(u)

    so a spatially uniform temperature is preserved even when the
    numerical velocity divergence is not exactly zero.

    The latent-heat source uses the same explicitly evaluated
    three-phase phase-change source as the pressure projection:

        S_alpha_i = -[(1+phi)/2 * R_c + c/2 * R_phi].

    ice_volume_source = S_alpha_i has units 1/s.  LATENT_VOL has units
    J/m^3, so Q_latent = LATENT_VOL*S_alpha_i has units W/m^3.
    With the present sign convention, freezing gives S_alpha_i>0 and
    therefore Q_latent>0, i.e. latent heat is released into the energy
    equation.
    """
    if numba_available:
        return _update_temperature_numba(
            temp_old, rho_cp_new, kappa_new, ice_volume_source, mu_new, u, v,
            dx_grid, dy_grid, dt_step, t_bottom_wall, t_top_wall, top_fixed_temperature_bc, latent_vol_value,
        )

    # --------------------------------------------------------
    # Temperature advection:
    # u·grad(T) = div(Tu) - T div(u)
    # --------------------------------------------------------
    adv_temp = (
        divergence_scalar_flux(temp_old, u, v)
        - temp_old * divergence_faces(u, v)
    )

    # --------------------------------------------------------
    # Heat conduction
    # --------------------------------------------------------
    conduction = diffusion_variable(
        kappa_new, temp_old
    )

    # --------------------------------------------------------
    # Latent heat from the derived ice-volume production rate.
    #
    # ice_volume_source = S_alpha_i [1/s]
    # LATENT_VOL         = volumetric latent heat [J/m^3]
    # latent_source      = Q_latent [W/m^3]
    #
    # Freezing -> ice_volume_source > 0 -> latent_source > 0.
    # --------------------------------------------------------
    latent_source = latent_vol_value * ice_volume_source

    # --------------------------------------------------------
    # Viscous dissipation
    # --------------------------------------------------------
    phi_visc = viscous_dissipation(
        mu_new, u, v
    )

    # --------------------------------------------------------
    # Direct temperature update
    # --------------------------------------------------------
    rho_cp_eff = np.maximum(
        rho_cp_new,
        1.0e-30,
    )

    temp_new = temp_old + dt_step * (
        -adv_temp
        + (
            conduction
            + latent_source
            + phi_visc
        ) / rho_cp_eff
    )

    return temp_new


# Momentum predictor


def viscous_force_faces(
    mu: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the viscous-stress divergence on the velocity faces.

    The stress is mu * [grad(u) + grad(u)^T - (2/3) div(u) I].
    """

    # --------------------------------------------------------
    # Cell-centred normal derivatives and divergence.
    # u is stored on x-faces, v on y-faces.
    # --------------------------------------------------------
    du_dx = (u[:, 1:] - u[:, :-1]) / dx_grid
    dv_dy = (v[1:, :] - v[:-1, :]) / dy_grid
    div_c = du_dx + dv_dy

    # Normal stresses at cell centres.
    tau_xx = mu * (
        2.0 * du_dx
        - (2.0 / 3.0) * div_c
    )
    tau_yy = mu * (
        2.0 * dv_dy
        - (2.0 / 3.0) * div_c
    )

    # --------------------------------------------------------
    # Shear stress tau_xy at cell corners.
    #
    # Interior corner (j,i):
    #   d(v)/dx = [v(j,i)-v(j,i-1)]/DX
    #   d(u)/dy = [u(j,i)-u(j-1,i)]/DY
    #
    # mu is the arithmetic average of the four surrounding cells.
    # --------------------------------------------------------
    tau_xy = np.zeros((ny_cells + 1, nx_cells + 1), dtype=float)

    # Interior y-corners, internal x locations.
    mu_corner = 0.25 * (
        mu[:-1, :-1]
        + mu[:-1, 1:]
        + mu[1:, :-1]
        + mu[1:, 1:]
    )

    dv_dx_corner = (
        v[1:ny_cells, 1:] - v[1:ny_cells, :-1]
    ) / dx_grid

    du_dy_corner = (
        u[1:, 1:nx_cells] - u[:-1, 1:nx_cells]
    ) / dy_grid

    tau_xy[1:ny_cells, 1:nx_cells] = mu_corner * (
        dv_dx_corner + du_dy_corner
    )

    # Periodic x-corner: surrounding cells are NX-1 and 0.
    mu_corner_p = 0.25 * (
        mu[:-1, -1]
        + mu[:-1, 0]
        + mu[1:, -1]
        + mu[1:, 0]
    )

    dv_dx_corner_p = (
        v[1:ny_cells, 0] - v[1:ny_cells, -1]
    ) / dx_grid

    du_dy_corner_p = (
        u[1:, 0] - u[:-1, 0]
    ) / dy_grid

    tau_xy[1:ny_cells, 0] = mu_corner_p * (
        dv_dx_corner_p + du_dy_corner_p
    )
    tau_xy[1:ny_cells, -1] = tau_xy[1:ny_cells, 0]

    # Bottom wall: no-slip.  Use wall tangential velocity u_wall=0.
    # The wall is half a cell below the first u row, so
    # du/dy |_wall ≈ (u_first - 0)/(0.5*DY).
    # The normal velocity is zero at the wall, so dv/dx at the wall is zero.
    mu_bottom_corner = np.empty(nx_cells + 1, dtype=float)
    mu_bottom_corner[1:nx_cells] = 0.5 * (
        mu[0, :-1] + mu[0, 1:]
    )
    mu_bottom_corner[0] = 0.5 * (
        mu[0, -1] + mu[0, 0]
    )
    mu_bottom_corner[-1] = mu_bottom_corner[0]

    tau_xy[0, :] = (
        mu_bottom_corner
        * (u[0, :] / (0.5 * dy_grid))
    )

    # Top outlet: zero-normal-gradient / zero tangential shear.
    tau_xy[-1, :] = 0.0

    # --------------------------------------------------------
    # div(tau) directly on staggered faces.
    # --------------------------------------------------------
    visc_u = np.zeros_like(u)
    visc_v = np.zeros_like(v)

    # x-velocity: d(tau_xx)/dx + d(tau_xy)/dy
    visc_u[:, 1:nx_cells] = (
        (tau_xx[:, 1:] - tau_xx[:, :-1]) / dx_grid
        + (tau_xy[1:, 1:nx_cells] - tau_xy[:-1, 1:nx_cells]) / dy_grid
    )

    # periodic x-face
    visc_u[:, 0] = (
        (tau_xx[:, 0] - tau_xx[:, -1]) / dx_grid
        + (tau_xy[1:, 0] - tau_xy[:-1, 0]) / dy_grid
    )
    visc_u[:, -1] = visc_u[:, 0]

    # y-velocity: d(tau_xy)/dx + d(tau_yy)/dy
    visc_v[1:ny_cells, :] = (
        (tau_xy[1:ny_cells, 1:] - tau_xy[1:ny_cells, :-1]) / dx_grid
        + (tau_yy[1:, :] - tau_yy[:-1, :]) / dy_grid
    )

    # bottom/top are handled by apply_velocity_bc / outlet extrapolation.
    visc_v[0, :] = 0.0
    visc_v[-1, :] = 0.0

    return visc_u, visc_v


def surface_force_faces(
    phi: np.ndarray,
    mu_phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate mu_phi * grad(phi) on the velocity faces."""
    surf_u = np.zeros((ny_cells, nx_cells + 1), dtype=float)
    surf_v = np.zeros((ny_cells + 1, nx_cells), dtype=float)

    # x/u faces: internal
    mu_u = 0.5 * (mu_phi[:, 1:] + mu_phi[:, :-1])
    dphi_dx_u = (phi[:, 1:] - phi[:, :-1]) / dx_grid
    surf_u[:, 1:nx_cells] = mu_u * dphi_dx_u

    # periodic x face
    mu_up = 0.5 * (mu_phi[:, 0] + mu_phi[:, -1])
    dphi_dx_up = (phi[:, 0] - phi[:, -1]) / dx_grid
    surf_u[:, 0] = mu_up * dphi_dx_up
    surf_u[:, -1] = surf_u[:, 0]

    # y/v faces: internal
    mu_v = 0.5 * (mu_phi[1:, :] + mu_phi[:-1, :])
    dphi_dy_v = (phi[1:, :] - phi[:-1, :]) / dy_grid
    surf_v[1:ny_cells, :] = mu_v * dphi_dy_v

    # No normal capillary-force contribution is used on the outer faces.
    surf_v[0, :] = 0.0
    surf_v[-1, :] = 0.0

    return surf_u, surf_v


def momentum_convection_faces(
    rho: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the conservative momentum-flux divergence on velocity faces."""
    conv_u = np.zeros_like(u)
    conv_v = np.zeros_like(v)

    # --------------------------------------------------------
    # u-momentum: div(rho * u * velocity)
    # --------------------------------------------------------
    # x-flux of u-momentum at cell centres between u faces
    rho_c = rho

    # u at cell centres
    uc = 0.5 * (u[:, 1:] + u[:, :-1])
    vc = 0.5 * (v[1:, :] + v[:-1, :])

    # flux_x_u at cell centres: rho * u * u
    flux_x_u = rho_c * uc * uc

    # flux_y_u at corners: rho_corner * v_corner * u_corner
    rho_corner = np.zeros((ny_cells + 1, nx_cells + 1), dtype=float)
    u_corner = np.zeros((ny_cells + 1, nx_cells + 1), dtype=float)
    v_corner = np.zeros((ny_cells + 1, nx_cells + 1), dtype=float)

    # interior corners
    rho_corner[1:ny_cells, 1:nx_cells] = 0.25 * (
        rho[:-1, :-1] + rho[:-1, 1:] + rho[1:, :-1] + rho[1:, 1:]
    )
    u_corner[1:ny_cells, 1:nx_cells] = 0.5 * (
        u[:-1, 1:nx_cells] + u[1:, 1:nx_cells]
    )
    v_corner[1:ny_cells, 1:nx_cells] = 0.5 * (
        v[1:ny_cells, :-1] + v[1:ny_cells, 1:]
    )

    # periodic x corners
    rho_corner[1:ny_cells, 0] = 0.25 * (
        rho[:-1, -1] + rho[:-1, 0] + rho[1:, -1] + rho[1:, 0]
    )
    rho_corner[1:ny_cells, -1] = rho_corner[1:ny_cells, 0]

    u_corner[1:ny_cells, 0] = 0.5 * (
        u[:-1, 0] + u[1:, 0]
    )
    u_corner[1:ny_cells, -1] = u_corner[1:ny_cells, 0]

    v_corner[1:ny_cells, 0] = 0.5 * (
        v[1:ny_cells, -1] + v[1:ny_cells, 0]
    )
    v_corner[1:ny_cells, -1] = v_corner[1:ny_cells, 0]

    # bottom/top corners
    rho_corner[0, :] = rho_corner[1, :]
    rho_corner[-1, :] = rho_corner[-2, :]
    u_corner[0, :] = 0.0
    u_corner[-1, :] = u_corner[-2, :]
    v_corner[0, :] = 0.0
    v_corner[-1, :] = v_corner[-2, :]

    flux_y_u = rho_corner * v_corner * u_corner

    # x derivative of x-flux to u faces
    conv_u[:, 1:nx_cells] += (
        flux_x_u[:, 1:] - flux_x_u[:, :-1]
    ) / dx_grid
    conv_u[:, 0] += (
        flux_x_u[:, 0] - flux_x_u[:, -1]
    ) / dx_grid
    conv_u[:, -1] = conv_u[:, 0]

    # y derivative of y-flux to u faces
    conv_u[:, 1:nx_cells] += (
        flux_y_u[1:, 1:nx_cells] - flux_y_u[:-1, 1:nx_cells]
    ) / dy_grid
    conv_u[:, 0] += (
        flux_y_u[1:, 0] - flux_y_u[:-1, 0]
    ) / dy_grid
    conv_u[:, -1] = conv_u[:, 0]

    # --------------------------------------------------------
    # v-momentum
    # --------------------------------------------------------
    # y-flux of v-momentum at cell centres: rho*v*v
    flux_y_v = rho_c * vc * vc

    # x-flux of v-momentum at corners: rho_corner*u_corner*v_corner
    flux_x_v = rho_corner * u_corner * v_corner

    # y derivative to v faces
    conv_v[1:ny_cells, :] += (
        flux_y_v[1:, :] - flux_y_v[:-1, :]
    ) / dy_grid

    # x derivative to v faces
    conv_v[1:ny_cells, :] += (
        flux_x_v[1:ny_cells, 1:] - flux_x_v[1:ny_cells, :-1]
    ) / dx_grid

    conv_v[0, :] = 0.0
    conv_v[-1, :] = conv_v[-2, :]

    return conv_u, conv_v


def momentum_predictor(
    rho_old: np.ndarray,
    rho_new: np.ndarray,
    mu: np.ndarray,
    phi: np.ndarray,
    c: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    mu_phi: np.ndarray,
    use_solid_damping: bool,
):
    """Advance momentum to the intermediate staggered velocity."""

    # Fixed-solid comparison case: damping rate on cell centres.
    damping_solid_power = 2.0
    damping_den_power = 3.0
    damping_eps = 1.0e-3
    if numba_available:
        return _momentum_predictor_numba(
            rho_old, rho_new, mu, phi, c, mu_phi, u, v,
            dx_grid, dy_grid, dt_step, gravity_x, gravity_y,
            use_solid_damping, damping_solid_power, damping_den_power, damping_eps,
        )

    src_x_c = rho_new * gravity_x
    src_y_c = rho_new * gravity_y
    visc_u, visc_v = viscous_force_faces(mu, u, v)
    surf_u, surf_v = surface_force_faces(phi, mu_phi)
    conv_u, conv_v = momentum_convection_faces(rho_new, u, v)

    u_star = u.copy()
    v_star = v.copy()

    if use_solid_damping:
        alpha_s = np.clip(-0.5 * c * (1.0 + phi), 0.0, 1.0)
        cd_cell = rho_new / dt_step + mu / dy_grid**2
        ad_cell = (
            cd_cell
            * alpha_s**damping_solid_power
            / ((1.0 - alpha_s)**damping_den_power
               + damping_eps)
        )
    else:
        ad_cell = None

    # --------------------------------------------------------
    # u faces
    # --------------------------------------------------------
    rho_u_old = np.zeros_like(u)
    rho_u_new = np.zeros_like(u)

    rho_u_old[:, 1:nx_cells] = 0.5 * (
        rho_old[:, 1:] + rho_old[:, :-1]
    )
    rho_u_new[:, 1:nx_cells] = 0.5 * (
        rho_new[:, 1:] + rho_new[:, :-1]
    )

    rho_u_old[:, 0] = 0.5 * (
        rho_old[:, 0] + rho_old[:, -1]
    )
    rho_u_old[:, -1] = rho_u_old[:, 0]

    rho_u_new[:, 0] = 0.5 * (
        rho_new[:, 0] + rho_new[:, -1]
    )
    rho_u_new[:, -1] = rho_u_new[:, 0]

    src_u = np.zeros_like(u)
    src_u[:, 1:nx_cells] = 0.5 * (
        src_x_c[:, 1:] + src_x_c[:, :-1]
    )
    src_u[:, 0] = 0.5 * (
        src_x_c[:, 0] + src_x_c[:, -1]
    )
    src_u[:, -1] = src_u[:, 0]

    if use_solid_damping:
        ad_u = 0.5 * (ad_cell[:, 1:] + ad_cell[:, :-1])
        denom_u = rho_u_new[:, 1:nx_cells] + dt_step * ad_u
    else:
        denom_u = rho_u_new[:, 1:nx_cells]

    u_star[:, 1:nx_cells] = (
        rho_u_old[:, 1:nx_cells] * u[:, 1:nx_cells]
        + dt_step * (
            -conv_u[:, 1:nx_cells]
            + visc_u[:, 1:nx_cells]
            + surf_u[:, 1:nx_cells]
            + src_u[:, 1:nx_cells]
        )
    ) / np.maximum(denom_u, 1.0e-30)

    if use_solid_damping:
        ad_uper = 0.5 * (ad_cell[:, 0] + ad_cell[:, -1])
        denom_uper = rho_u_new[:, 0] + dt_step * ad_uper
    else:
        denom_uper = rho_u_new[:, 0]

    uper = (
        rho_u_old[:, 0] * 0.5 * (u[:, 0] + u[:, -1])
        + dt_step * (
            -conv_u[:, 0]
            + visc_u[:, 0]
            + surf_u[:, 0]
            + src_u[:, 0]
        )
    ) / np.maximum(denom_uper, 1.0e-30)

    u_star[:, 0] = uper
    u_star[:, -1] = uper

    # --------------------------------------------------------
    # v faces
    # --------------------------------------------------------
    rho_v_old = np.zeros_like(v)
    rho_v_new = np.zeros_like(v)

    rho_v_old[1:ny_cells, :] = 0.5 * (
        rho_old[1:, :] + rho_old[:-1, :]
    )
    rho_v_new[1:ny_cells, :] = 0.5 * (
        rho_new[1:, :] + rho_new[:-1, :]
    )

    # boundary extensions
    rho_v_old[0, :] = rho_old[0, :]
    rho_v_old[-1, :] = rho_old[-1, :]
    rho_v_new[0, :] = rho_new[0, :]
    rho_v_new[-1, :] = rho_new[-1, :]

    src_v = np.zeros_like(v)
    src_v[1:ny_cells, :] = 0.5 * (
        src_y_c[1:, :] + src_y_c[:-1, :]
    )
    src_v[0, :] = src_y_c[0, :]
    src_v[-1, :] = src_y_c[-1, :]

    if use_solid_damping:
        ad_v = 0.5 * (ad_cell[1:, :] + ad_cell[:-1, :])
        denom_v = rho_v_new[1:ny_cells, :] + dt_step * ad_v
    else:
        denom_v = rho_v_new[1:ny_cells, :]

    v_star[1:ny_cells, :] = (
        rho_v_old[1:ny_cells, :] * v[1:ny_cells, :]
        + dt_step * (
            -conv_v[1:ny_cells, :]
            + visc_v[1:ny_cells, :]
            + surf_v[1:ny_cells, :]
            + src_v[1:ny_cells, :]
        )
    ) / np.maximum(denom_v, 1.0e-30)

    v_star[0, :] = 0.0
    v_star[-1, :] = v_star[-2, :]

    apply_velocity_bc(u_star, v_star)
    return u_star, v_star


# Pressure splitting and face-velocity correction


def _pressure_laplacian(p: np.ndarray) -> np.ndarray:

    if numba_available:
        return _pressure_laplacian_numba(p, dx_grid, dy_grid)

    lap_x = (
        np.roll(p, -1, axis=1)
        - 2.0 * p
        + np.roll(p, 1, axis=1)
    ) / dx_grid**2

    lap_y = np.empty_like(p)

    # bottom Neumann ghost: p_ghost = p[0]
    lap_y[0, :] = (
        p[1, :] - p[0, :]
    ) / dy_grid**2

    # interior
    lap_y[1:-1, :] = (
        p[2:, :]
        - 2.0 * p[1:-1, :]
        + p[:-2, :]
    ) / dy_grid**2

    # top outlet ghost: p_ghost = 0
    lap_y[-1, :] = (
        0.0
        - 2.0 * p[-1, :]
        + p[-2, :]
    ) / dy_grid**2

    return lap_x + lap_y


def _solve_pressure_fft_tridiagonal(rhs: np.ndarray) -> np.ndarray:

    rhs_hat = np.fft.rfft(rhs, axis=1)
    nmodes = rhs_hat.shape[1]

    # Fixed-grid spectral coefficients are precomputed once at startup.
    lambda_x = pressure_lambda_x
    ay = pressure_ay

    if numba_available:
        p_hat = _pressure_thomas_modes_numba(rhs_hat, lambda_x, ay)
        return np.fft.irfft(p_hat, n=nx_cells, axis=1).real

    # NumPy implementation of the Thomas algorithm for all Fourier modes.
    cprime = np.zeros((ny_cells, nmodes), dtype=np.complex128)
    dprime = np.zeros((ny_cells, nmodes), dtype=np.complex128)

    # Bottom row:
    # (p_1 - p_0)/dy^2 + lambda_x*p_0 = rhs_0
    b0 = lambda_x - ay
    cprime[0, :] = ay / b0
    dprime[0, :] = rhs_hat[0, :] / b0

    # Interior rows.
    bmid = lambda_x - 2.0 * ay

    for j in range(1, ny_cells):
        denom = bmid - ay * cprime[j - 1, :]

        if j < ny_cells - 1:
            cprime[j, :] = ay / denom

        dprime[j, :] = (
            rhs_hat[j, :]
            - ay * dprime[j - 1, :]
        ) / denom

    p_hat = np.empty_like(rhs_hat)
    p_hat[-1, :] = dprime[-1, :]

    for j in range(ny_cells - 2, -1, -1):
        p_hat[j, :] = (
            dprime[j, :]
            - cprime[j, :] * p_hat[j + 1, :]
        )

    p = np.fft.irfft(
        p_hat,
        n=nx_cells,
        axis=1,
    ).real

    return p


def _extrapolate_pressure(
    p_old: np.ndarray,
    p_older: np.ndarray,
    step: int,
) -> np.ndarray:
    """Use the initial pressure at step one and linear extrapolation thereafter."""
    if step == 1:
        return p_old.copy()

    return 2.0 * p_old - p_older


def _pressure_poisson_rhs(
    u_star: np.ndarray,
    v_star: np.ndarray,
    rho: np.ndarray,
    phat: np.ndarray,
    s_div: np.ndarray,
) -> np.ndarray:
    """Build the constant-coefficient Poisson RHS with target divergence s_div.

    lap(p) = rho0 * (div(u_star) - s_div) / dt
           + div[(1 - rho0/rho_face) * grad(phat)].
    """
    rho0 = min(rho_air_value, rho_water_value)

    if numba_available:
        return _pressure_rhs_numba(
            u_star, v_star, rho, phat, s_div,
            dx_grid, dy_grid, dt_step, rho0,
        )

    base = (
        divergence_faces(u_star, v_star)
        - s_div
    ) / dt_step

    # Variable-density pressure-splitting correction:
    # div{ [1-rho0/rho_face] grad(phat) }.
    fx = np.zeros((ny_cells, nx_cells + 1), dtype=float)
    fy = np.zeros((ny_cells + 1, nx_cells), dtype=float)

    # x internal faces
    rho_x = 0.5 * (
        rho[:, 1:] + rho[:, :-1]
    )
    coef_x = 1.0 - (
        rho0 / np.maximum(rho_x, 1.0e-30)
    )
    fx[:, 1:nx_cells] = (
        coef_x
        * (phat[:, 1:] - phat[:, :-1])
        / dx_grid
    )

    # x periodic face
    rho_xp = 0.5 * (
        rho[:, 0] + rho[:, -1]
    )
    coef_xp = 1.0 - (
        rho0 / np.maximum(rho_xp, 1.0e-30)
    )
    fx[:, 0] = (
        coef_xp
        * (phat[:, 0] - phat[:, -1])
        / dx_grid
    )
    fx[:, -1] = fx[:, 0]

    # y internal faces
    rho_y = 0.5 * (
        rho[1:, :] + rho[:-1, :]
    )
    coef_y = 1.0 - (
        rho0 / np.maximum(rho_y, 1.0e-30)
    )
    fy[1:ny_cells, :] = (
        coef_y
        * (phat[1:, :] - phat[:-1, :])
        / dy_grid
    )

    # bottom: phat ghost = first interior value -> zero gradient
    fy[0, :] = 0.0

    # top outlet: phat ghost = 0.
    # Use the last-cell density as the ghost-side continuation.
    coef_top = 1.0 - (
        rho0 / np.maximum(rho[-1, :], 1.0e-30)
    )
    fy[-1, :] = (
        coef_top
        * (0.0 - phat[-1, :])
        / dy_grid
    )

    split_corr = (
        (fx[:, 1:] - fx[:, :-1]) / dx_grid
        + (fy[1:, :] - fy[:-1, :]) / dy_grid
    )

    return rho0 * base + split_corr


def solve_split_pressure(
    u_star: np.ndarray,
    v_star: np.ndarray,
    rho: np.ndarray,
    p_old: np.ndarray,
    p_older: np.ndarray,
    step: int,
    s_div: np.ndarray,
    report: bool,
):

    phat = _extrapolate_pressure(
        p_old,
        p_older,
        step,
    )

    rhs = _pressure_poisson_rhs(
        u_star,
        v_star,
        rho,
        phat,
        s_div=s_div,
    )

    p = _solve_pressure_fft_tridiagonal(
        rhs
    )

    # The residual is diagnostic only and does not enter the pressure solution.
    # Avoid a full extra Laplacian on steps where nothing is printed.
    if report:
        lhs = _pressure_laplacian(p)
        rhs_scale = max(float(np.max(np.abs(rhs))), 1.0)
        pres_res = float(np.max(np.abs(lhs - rhs)) / rhs_scale)
    else:
        pres_res = np.nan

    return p, phat, pres_res


def correct_velocity(
    u_star: np.ndarray,
    v_star: np.ndarray,
    rho: np.ndarray,
    p: np.ndarray,
    phat: np.ndarray,
):
    """Apply both the solved and extrapolated pressure-gradient terms.

    u_new = u_star - dt/rho0 * grad(p)
                   - dt * (1/rho_face - 1/rho0) * grad(phat).
    """
    rho0 = min(rho_air_value, rho_water_value)

    if numba_available:
        u_new, v_new = _velocity_correction_numba(
            u_star, v_star, rho, p, phat,
            dx_grid, dy_grid, dt_step, rho0,
        )
        apply_velocity_bc(
            u_new, v_new, preserve_top_normal=True
        )
        return u_new, v_new

    u_new = u_star.copy()
    v_new = v_star.copy()

    # --------------------------------------------------------
    # x / u faces
    # --------------------------------------------------------
    rho_u = 0.5 * (
        rho[:, 1:] + rho[:, :-1]
    )
    invrho_u = 1.0 / np.maximum(
        rho_u, 1.0e-30
    )

    gradp_u = (
        p[:, 1:] - p[:, :-1]
    ) / dx_grid
    gradphat_u = (
        phat[:, 1:] - phat[:, :-1]
    ) / dx_grid

    u_new[:, 1:nx_cells] = (
        u_star[:, 1:nx_cells]
        - dt_step / rho0 * gradp_u
        - dt_step
        * (invrho_u - 1.0 / rho0)
        * gradphat_u
    )

    # periodic x face
    rho_up = 0.5 * (
        rho[:, 0] + rho[:, -1]
    )
    invrho_up = 1.0 / np.maximum(
        rho_up, 1.0e-30
    )

    gradp_up = (
        p[:, 0] - p[:, -1]
    ) / dx_grid
    gradphat_up = (
        phat[:, 0] - phat[:, -1]
    ) / dx_grid

    uper = (
        0.5 * (
            u_star[:, 0]
            + u_star[:, -1]
        )
        - dt_step / rho0 * gradp_up
        - dt_step
        * (invrho_up - 1.0 / rho0)
        * gradphat_up
    )

    u_new[:, 0] = uper
    u_new[:, -1] = uper

    # --------------------------------------------------------
    # y / v faces
    # --------------------------------------------------------
    rho_v = 0.5 * (
        rho[1:, :] + rho[:-1, :]
    )
    invrho_v = 1.0 / np.maximum(
        rho_v, 1.0e-30
    )

    gradp_v = (
        p[1:, :] - p[:-1, :]
    ) / dy_grid
    gradphat_v = (
        phat[1:, :] - phat[:-1, :]
    ) / dy_grid

    v_new[1:ny_cells, :] = (
        v_star[1:ny_cells, :]
        - dt_step / rho0 * gradp_v
        - dt_step
        * (invrho_v - 1.0 / rho0)
        * gradphat_v
    )

    # bottom wall
    v_new[0, :] = 0.0

    # top outlet: p ghost = 0 and phat ghost = 0, exactly as boundp().
    invrho_top = 1.0 / np.maximum(
        rho[-1, :], 1.0e-30
    )

    gradp_top = (
        0.0 - p[-1, :]
    ) / dy_grid
    gradphat_top = (
        0.0 - phat[-1, :]
    ) / dy_grid

    v_new[-1, :] = (
        v_star[-1, :]
        - dt_step / rho0 * gradp_top
        - dt_step
        * (invrho_top - 1.0 / rho0)
        * gradphat_top
    )

    # Keep the pressure-corrected outlet normal velocity.
    apply_velocity_bc(
        u_new,
        v_new,
        preserve_top_normal=True,
    )

    return u_new, v_new


# Rigid ice motion


def project_rigid_velocity(
    u_ns: np.ndarray,
    v_ns: np.ndarray,
    phi: np.ndarray,
    c: np.ndarray,
):
    """Fit the planar ice velocity and blend it into the corrected face field.

    The cell-centred fit uses rho_ice * alpha_ice**4 for translation and
    rotation. Face weights alpha_ice**4 blend toward that rigid velocity.
    """
    if numba_available:
        u_ice, v_ice, omega_ice, x_ice, y_ice = (
            _project_rigid_velocity_numba(
                u_ns, v_ns, phi, c,
                rho_ice_value, dx_grid, dy_grid, lx
            )
        )

        apply_velocity_bc(u_ns, v_ns, preserve_top_normal=True)

        return (
            u_ns, v_ns,
            u_ice, v_ice, omega_ice,
            x_ice, y_ice,
        )

    # NumPy implementation of the same weighted fit.
    weight_power = 4.0
    alpha_s = np.clip(
        -0.5 * c * (1.0 + phi),
        0.0, 1.0,
    )
    weight = rho_ice_value * alpha_s**weight_power
    wsum = float(np.sum(weight))

    if wsum <= 1.0e-12:
        return (
            u_ns, v_ns,
            0.0, 0.0, 0.0,
            0.5 * lx, 0.0,
        )

    u_cell = 0.5 * (u_ns[:, :-1] + u_ns[:, 1:])
    v_cell = 0.5 * (v_ns[:-1, :] + v_ns[1:, :])

    x_ice = float(np.sum(weight * x_grid) / wsum)
    y_ice = float(np.sum(weight * y_grid) / wsum)
    u_ice = float(np.sum(weight * u_cell) / wsum)
    v_ice = float(np.sum(weight * v_cell) / wsum)

    rx = x_grid - x_ice
    rx = (rx + 0.5 * lx) % lx - 0.5 * lx
    ry = y_grid - y_ice

    inertia = float(np.sum(weight * (rx**2 + ry**2)))
    if inertia > 1.0e-12:
        omega_ice = float(
            np.sum(
                weight * (
                    rx * (v_cell - v_ice)
                    - ry * (u_cell - u_ice)
                )
            ) / inertia
        )
    else:
        omega_ice = 0.0

    u_new = u_ns.copy()
    v_new = v_ns.copy()

    # u faces
    alpha_u = np.zeros_like(u_new)
    alpha_u[:, 1:nx_cells] = 0.5 * (
        alpha_s[:, 1:] + alpha_s[:, :-1]
    )
    alpha_u[:, 0] = 0.5 * (
        alpha_s[:, 0] + alpha_s[:, -1]
    )
    alpha_u[:, -1] = alpha_u[:, 0]
    w_u = np.clip(alpha_u, 0.0, 1.0)**weight_power

    y_u = y[:, None]
    u_rigid = u_ice - omega_ice * (y_u - y_ice)
    u_new = (
        (1.0 - w_u) * u_ns
        + w_u * u_rigid
    )

    # v faces
    alpha_v = np.zeros_like(v_new)
    alpha_v[1:ny_cells, :] = 0.5 * (
        alpha_s[1:, :] + alpha_s[:-1, :]
    )
    alpha_v[0, :] = alpha_s[0, :]
    alpha_v[-1, :] = alpha_s[-1, :]
    w_v = np.clip(alpha_v, 0.0, 1.0)**weight_power

    x_v = x[None, :]
    rx_v = x_v - x_ice
    rx_v = (rx_v + 0.5 * lx) % lx - 0.5 * lx
    v_rigid = v_ice + omega_ice * rx_v

    v_new = (
        (1.0 - w_v) * v_ns
        + w_v * v_rigid
    )

    apply_velocity_bc(
        u_new, v_new,
        preserve_top_normal=True,
    )

    return (
        u_new, v_new,
        u_ice, v_ice, omega_ice,
        x_ice, y_ice,
    )


# Initial state and output


def initialize():
    """Initialize the sessile ice cap, trapped bubbles and exterior air."""

    # 1. Signed distance to the circular-cap outer ice/air interface:
    #    positive inside the droplet and negative outside.
    r_outer = np.sqrt(
        (x_grid - droplet_xc)**2 + (y_grid - droplet_yc)**2
    )
    d_condensed = droplet_radius - r_outer

    # 2. Union of all gas cavities with exterior air (from bubble_specs).
    #    Signed gas distance is positive in condensed phase, negative in air.
    d_gas = d_condensed
    for xb, yb, rb in bubble_specs:
        r_bubble = np.sqrt((x_grid - xb)**2 + (y_grid - yb)**2)
        d_bubble = r_bubble - rb
        d_gas = np.minimum(d_gas, d_bubble)

    phi = np.tanh(d_gas / (np.sqrt(2.0) * xi_phi_value))
    phi = np.clip(phi, -1.0, 1.0)

    # A thin liquid seed at the wall initiates phase change.
    liquid_seed_thickness = 2.0 * xi_c_value
    c = -0.5 * (
        1.0 + np.tanh(
            (y_grid - liquid_seed_thickness)
            / (np.sqrt(2.0) * xi_c_value)
        )
    )
    c = np.clip(c, -1.0, 0.0)

    # Blend initial temperatures across the ice–air interface.
    alpha_air_init = np.clip(0.5 * (1.0 - phi), 0.0, 1.0)
    temp = (1.0 - alpha_air_init) * t_ice_initial + alpha_air_init * t_hot_initial

    u = np.zeros((ny_cells, nx_cells + 1), dtype=float)
    v = np.zeros((ny_cells + 1, nx_cells), dtype=float)
    p = np.zeros((ny_cells, nx_cells), dtype=float)
    apply_velocity_bc(u, v)
    return phi, c, temp, u, v, p


def droplet_top_height(phi: np.ndarray) -> float:
    """Diagnostic only: highest interpolated phi=0 droplet-air crossing."""
    heights = []

    for i in range(nx_cells):
        col = phi[:, i]
        idx = np.where(
            (col[:-1] >= 0.0)
            & (col[1:] < 0.0)
        )[0]

        for j in idx:
            p0 = col[j]
            p1 = col[j + 1]
            frac = p0 / (p0 - p1) if p0 != p1 else 0.5
            heights.append(
                y[j] + frac * (y[j + 1] - y[j])
            )

    if not heights:
        return np.nan

    return float(np.max(heights))


def write_vtk(
    filename,
    phi,
    c,
    temp,
    u,
    v,
    p,
    alpha_air,
    alpha_water,
    alpha_ice,
):
    """Write a ParaView-readable legacy VTK file using STRUCTURED_POINTS.

    The numerical fields are cell-centred in the solver. For simple and robust
    ParaView visualization, they are written here as POINT_DATA on a regular
    NX x NY x 1 structured grid whose coordinates coincide with the cell centres.
    """
    uc, vc = center_velocity(u, v)

    rho = (
        alpha_air * rho_air_value
        + alpha_water * rho_water_value
        + alpha_ice * rho_ice_value
    )

    npoints = nx_cells * ny_cells

    # ParaView's legacy ASCII VTK reader can occasionally choke on
    # extremely tiny floating-point values (e.g. 1e-304--1e-312) and
    # misinterpret them as attribute keywords. Clean only the VTK output;
    # the solver arrays and NPZ output remain completely unchanged.
    vtk_tiny_cutoff = 1.0e-300

    def vtk_clean(val):
        val = float(val)

        # Keep the VTK visualization file readable if an invalid value appears.
        # Solver diagnostics should still be checked separately if this triggers.
        if not np.isfinite(val):
            return 0.0

        # Remove numerically meaningless tiny values that can confuse
        # ParaView's legacy ASCII reader.
        if abs(val) < vtk_tiny_cutoff:
            return 0.0

        return val

    def write_scalar(f, name, arr):
        f.write(f"SCALARS {name} double 1\n")
        f.write("LOOKUP_TABLE default\n")
        for val in np.asarray(arr).ravel(order="C"):
            val = vtk_clean(val)
            f.write(f"{val:.16e}\n")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("2D three-phase ice melting\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")

        # One 2-D plane. Coordinates correspond to solver cell centres.
        f.write(f"DIMENSIONS {nx_cells} {ny_cells} 1\n")
        f.write(f"ORIGIN {x[0]:.16e} {y[0]:.16e} 0.0\n")
        f.write(f"SPACING {dx_grid:.16e} {dy_grid:.16e} 1.0\n")
        f.write(f"POINT_DATA {npoints}\n")

        # Density is written directly so ParaView can display it immediately.
        write_scalar(f, "rho", rho)
        write_scalar(f, "phi", phi)
        write_scalar(f, "c", c)
        write_scalar(f, "T", temp)
        write_scalar(f, "p", p)
        write_scalar(f, "alpha_air", alpha_air)
        write_scalar(f, "alpha_water", alpha_water)
        write_scalar(f, "alpha_ice", alpha_ice)

        f.write("VECTORS velocity double\n")
        for j in range(ny_cells):
            for i in range(nx_cells):
                uu = vtk_clean(uc[j, i])
                vv = vtk_clean(vc[j, i])
                f.write(
                    f"{uu:.16e} "
                    f"{vv:.16e} "
                    "0.0000000000000000e+00\n"
                )


def save_state(step, phi, c, temp, u, v, p):
    """Write a numbered VTK snapshot."""
    alpha_air, alpha_water, alpha_ice = phase_fractions(phi, c)
    filename = os.path.join(output_dir, f"state_{step:07d}.vtk")
    write_vtk(filename, phi, c, temp, u, v, p, alpha_air, alpha_water, alpha_ice)


def diagnostics(
    step,
    time_now,
    phi,
    c,
    temp,
    u,
    v,
    s_div=None,
    pres_res=0.0,
):
    aa, aw, ai = phase_fractions(
        phi, c
    )

    alpha_sum_error = np.max(
        np.abs(aa + aw + ai - 1.0)
    )

    div = divergence_faces(u, v)

    if s_div is None:
        s_div = np.zeros_like(div)

    div_error = div - s_div
    div_err_linf = np.max(np.abs(div_error))
    s_div_linf = np.max(np.abs(s_div))

    uc, vc = center_velocity(u, v)
    speed = np.sqrt(
        uc**2 + vc**2
    )

    droplet_top_y = droplet_top_height(phi)
    water_fraction = np.mean(aw)
    air_fraction = np.mean(aa)
    ice_fraction = np.mean(ai)
    water_area_mm2 = np.sum(aw) * dx_grid * dy_grid * 1.0e6
    ice_area_mm2 = np.sum(ai) * dx_grid * dy_grid * 1.0e6

    print(
        f"step={step:7d} "
        f"t={time_now:11.4e} s  "
        f"droplet_top={droplet_top_y*1e3:8.4f} mm  "
        f"ice_area={ice_area_mm2:8.5f} mm2  "
        f"water_area={water_area_mm2:8.5f} mm2  "
        f"water_frac={water_fraction:8.5f}  "
        f"air_frac={air_fraction:8.5f}  "
        f"ice_frac={ice_fraction:8.5f}  "
        f"umax={np.max(speed):.3e}  "
        f"c=[{c.min(): .3e},{c.max(): .3e}]  "
        f"T=[{temp.min():.4f},{temp.max():.4f}] K  "
        f"ice_max={np.max(ai):.3e}  "
        f"Sdiv_inf={s_div_linf:.3e}  "
        f"div_err_inf={div_err_linf:.3e}  "
        f"Pres={pres_res:.3e}  "
        f"sum_alpha_err={alpha_sum_error:.3e}"
    )


# Simulation


def warmup_numba_kernels(phi, c, temp, u, v, p, use_solid_damping, use_rigid_velocity):
    """Compile the selected kernels before timing the time loop."""
    if not numba_available:
        return

    active_threads = min(numba_num_threads, config.NUMBA_NUM_THREADS)
    set_num_threads(active_threads)
    print(f"Numba solver threads = {active_threads}")

    theta = prescribed_contact_angle_deg(0.0)
    phi_trial, mu_phi_trial, r_phi = update_ch(phi, c, u, v, theta)
    c_trial, r_c = update_ac(c, temp, u, v)
    update_ch(phi_trial, c_trial, u, v, theta, mu_phi_prev=mu_phi_trial.copy())
    ice_source, s_div = phase_change_sources(phi, c, r_phi, r_c)
    rho, mu, kappa, rho_cp = material_properties_from_phase(phi_trial, c_trial)
    update_temperature(temp, rho_cp, kappa, ice_source, mu, u, v)
    u_star, v_star = momentum_predictor(
        rho, rho, mu, phi_trial, c_trial, u, v, mu_phi_trial, use_solid_damping,
    )
    p_trial, phat, _ = solve_split_pressure(u_star, v_star, rho, p, p, 1, s_div, report=True)
    u_trial, v_trial = correct_velocity(u_star, v_star, rho, p_trial, phat)
    if use_rigid_velocity:
        project_rigid_velocity(u_trial, v_trial, phi_trial, c_trial)


def main():
    if ice_velocity_treatment not in ("rigid", "damped", "fluid"):
        raise ValueError('ice_velocity_treatment must be "rigid", "damped" or "fluid"')
    use_rigid_velocity = ice_velocity_treatment == "rigid"
    use_solid_damping = ice_velocity_treatment == "damped"
    os.makedirs(output_dir, exist_ok=True)

    print("Two-dimensional three-phase phase-field simulation of ice melting")
    print(f"Grid {nx_cells} x {ny_cells}, domain {lx*1e3:.3f} mm x {ly*1e3:.3f} mm")
    print(f"Time step {dt_step:.3e} s, {n_steps} steps, final time {n_steps*dt_step:.6e} s")
    print(f"Ice velocity treatment = {ice_velocity_treatment}")
    print(f"Ice cap radius {droplet_radius*1e3:.3f} mm with {len(bubble_specs)} trapped bubbles")
    for index, (xb, yb, rb) in enumerate(bubble_specs, start=1):
        print(f"  Bubble {index}: x={xb*1e3:.3f}, y={yb*1e3:.3f}, R={rb*1e3:.3f} mm")
    print(f"Initial ice and air temperatures {t_ice_initial:.2f} K and {t_hot_initial:.2f} K")
    print(f"Bottom wall {t_bottom_wall:.2f} K, top thermal boundary {top_thermal_bc}")
    if not numba_available:
        print("Using the NumPy solver")

    phi, c, temp, u, v, p = initialize()
    rho, _, _, _ = material_properties_from_phase(phi, c)
    warmup_numba_kernels(phi, c, temp, u, v, p, use_solid_damping, use_rigid_velocity)
    diagnostics(0, 0.0, phi, c, temp, u, v)
    save_state(0, phi, c, temp, u, v, p)

    p_older = p.copy()
    mu_phi_cache = None
    profile = dict.fromkeys((
        "CH", "AC", "phase_sources", "properties", "energy", "momentum",
        "pressure_solve", "velocity_correction", "rigid_projection",
        "diagnostics", "periodic_output", "finite_check",
    ), 0.0)

    wall_start = time.perf_counter()
    for step in range(1, n_steps + 1):
        time_now = step * dt_step
        report = step == 1 or (print_every > 0 and step % print_every == 0)
        rho_old = rho

        # Advance the Cahn–Hilliard and Allen–Cahn fields.
        start = time.perf_counter()
        time_bc = (step - 1) * dt_step
        wall_angle = prescribed_contact_angle_deg(time_bc)
        phi, mu_phi, r_phi = update_ch(phi, c, u, v, wall_angle, mu_phi_prev=mu_phi_cache)
        mu_phi_cache = mu_phi
        profile["CH"] += time.perf_counter() - start

        start = time.perf_counter()
        c, r_c = update_ac(c, temp, u, v)
        profile["AC"] += time.perf_counter() - start

        # Use the same phase-change rate for the energy and divergence sources.
        start = time.perf_counter()
        ice_volume_source, s_div = phase_change_sources(phi, c, r_phi, r_c)
        profile["phase_sources"] += time.perf_counter() - start

        start = time.perf_counter()
        rho, mu, kappa, rho_cp = material_properties_from_phase(phi, c)
        profile["properties"] += time.perf_counter() - start

        start = time.perf_counter()
        temp = update_temperature(temp, rho_cp, kappa, ice_volume_source, mu, u, v)
        profile["energy"] += time.perf_counter() - start

        start = time.perf_counter()
        u_star, v_star = momentum_predictor(
            rho_old, rho, mu, phi, c, u, v, mu_phi, use_solid_damping,
        )
        profile["momentum"] += time.perf_counter() - start

        # Apply the non-zero-divergence pressure projection.
        start = time.perf_counter()
        p_new, phat, pres_res = solve_split_pressure(
            u_star, v_star, rho, p, p_older, step, s_div, report,
        )
        profile["pressure_solve"] += time.perf_counter() - start

        start = time.perf_counter()
        u, v = correct_velocity(u_star, v_star, rho, p_new, phat)
        profile["velocity_correction"] += time.perf_counter() - start
        p_older, p = p, p_new

        start = time.perf_counter()
        if use_rigid_velocity:
            if report:
                div_err_before = float(np.max(np.abs(divergence_faces(u, v) - s_div)))
            u, v, u_ice, v_ice, omega_ice, x_ice, y_ice = project_rigid_velocity(u, v, phi, c)
            if report:
                div_err_after = float(np.max(np.abs(divergence_faces(u, v) - s_div)))
        profile["rigid_projection"] += time.perf_counter() - start

        if report:
            start = time.perf_counter()
            diagnostics(step, time_now, phi, c, temp, u, v, s_div=s_div, pres_res=pres_res)
            if enable_contact_angle_relaxation:
                print(
                    f"    Wall angle {wall_angle:.6f} deg at t={time_bc:.6e} s "
                    f"(equilibrium {contact_angle_deg:.6f} deg)"
                )
            if use_rigid_velocity:
                print(
                    f"    Rigid ice velocity U={u_ice:+.6e}, V={v_ice:+.6e} m/s, "
                    f"omega={omega_ice:+.6e} rad/s, "
                    f"centroid=({x_ice*1e3:.4f}, {y_ice*1e3:.4f}) mm"
                )
                print(f"    Divergence error before and after rigid blend "
                      f"{div_err_before:.3e} / {div_err_after:.3e} 1/s")
            profile["diagnostics"] += time.perf_counter() - start

        if save_state_every > 0 and step % save_state_every == 0:
            start = time.perf_counter()
            save_state(step, phi, c, temp, u, v, p)
            profile["periodic_output"] += time.perf_counter() - start

        if finite_check_every > 0 and step % finite_check_every == 0:
            start = time.perf_counter()
            finite_ok = all(np.isfinite(field).all() for field in (phi, c, temp, u, v, p))
            profile["finite_check"] += time.perf_counter() - start
            if not finite_ok:
                raise FloatingPointError(f"Non-finite field at step {step}")

    elapsed = time.perf_counter() - wall_start
    accounted = sum(profile.values())
    profile["other/loop overhead"] = max(0.0, elapsed - accounted)
    rate_scale = 1000.0 / max(n_steps, 1)
    share_scale = 100.0 / max(elapsed, 1.0e-30)
    print("\nTime-loop profile (excludes warm-up, initial output and final output)")
    print(f"steps profiled : {n_steps}")
    print(f"wall time      : {elapsed:.6f} s")
    for name, seconds in profile.items():
        print(f"{name:<20s}: {seconds:11.6f} s   {seconds*share_scale:7.2f}%   "
              f"{seconds*rate_scale:10.6f} s/1000 steps")

    aa, aw, ai = phase_fractions(phi, c)
    np.savez(
        os.path.join(output_dir, "final_state.npz"),
        x=x, y=y, phi=phi, c=c, temp=temp, u=u, v=v, p=p,
        alpha_air=aa, alpha_water=aw, alpha_ice=ai,
        step=n_steps, time=n_steps*dt_step,
    )
    write_vtk(
        os.path.join(output_dir, "final_state.vtk"),
        phi, c, temp, u, v, p, aa, aw, ai,
    )
    print(f"Results saved in {output_dir}")


if __name__ == "__main__":
    main()
