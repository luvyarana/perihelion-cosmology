"""Distances and predicted magnitudes in a flat universe.

Symbols: z is redshift, Om is the matter fraction today, and in a flat
universe dark energy makes up the rest, 1 - Om.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid

C_KM_S = 299_792.458  # speed of light
Z_GRID = np.linspace(0.0, 2.5, 4000)  # reaches past the farthest supernova, z = 2.26


def E_flat_lcdm(z, Om):
    """Expansion rate at redshift z, divided by today's rate."""
    return np.sqrt(Om * (1.0 + z) ** 3 + (1.0 - Om))


def dL_tilde_flat_lcdm(z_hd, z_hel, Om):
    """Luminosity distance in units of c/H0.

    z_hd is the limit of the integral; z_hel only appears in the prefactor.
    """
    # np.interp would return the last grid value for any z beyond the grid.
    if np.max(z_hd) > Z_GRID[-1]:
        raise ValueError(f"Redshift above the grid limit of {Z_GRID[-1]}")
    integral = cumulative_trapezoid(1.0 / E_flat_lcdm(Z_GRID, Om), Z_GRID, initial=0.0)
    return (1.0 + z_hel) * np.interp(z_hd, Z_GRID, integral)


def mu_flat_lcdm(z_hd, z_hel, Om, H0=70.0):
    """Distance modulus, for H0 in km/s/Mpc. Used only to compare with astropy."""
    dL_mpc = (C_KM_S / H0) * dL_tilde_flat_lcdm(z_hd, z_hel, Om)
    return 5.0 * np.log10(dL_mpc) + 25.0


def m_model_flat_lcdm(z_hd, z_hel, Om, M_script=23.81):
    """Predicted apparent magnitude. M_script absorbs both M_B and H0."""
    return 5.0 * np.log10(dL_tilde_flat_lcdm(z_hd, z_hel, Om)) + M_script
