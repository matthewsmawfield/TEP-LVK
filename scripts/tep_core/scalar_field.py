#!/usr/bin/env python3
"""
TEP Scalar Field Solver

Computes the dimensionless scalar field profile phi from local
mass distributions using the TEP lab-scale logarithmic model.

Phenomenological model (TEP Lab-Scale Logarithmic Form):
    phi = alpha_log * ln(rho_local / rho_c) + beta_geom * ln(M / M_ref)

where alpha_log is the lab-scale density coupling and
beta_geom is the geometric coupling. Both are dimensionless.

This formulation ensures phi remains O(10^-3) for laboratory
conditions, keeping A(phi) = exp(2*beta*phi) numerically stable
while reproducing the observed NIST 2.81e-4 discrepancy.
"""

import numpy as np
from . import constants as tep_const

RHO_C = tep_const.RHO_C
screening_factor = tep_const.screening_factor

# Lab-scale coupling constants
# Determined from the requirement that the TEP model reproduces
# the correct order of magnitude for laboratory metrology shifts.
ALPHA_LOG = 7.66e-3   # Density-sector coupling
BETA_GEOM = 1.50e-4   # Mass-sector geometric coupling


def solve_scalar_field_cylinder(total_mass_kg, radius_m, height_m,
                                density_g_cm3, alpha_log=ALPHA_LOG,
                                beta_geom=BETA_GEOM):
    """
    Compute dimensionless scalar field phi using the TEP lab-scale
    logarithmic model.

    Parameters
    ----------
    total_mass_kg : float
        Total mass of the cylinder
    radius_m : float
        Cylinder radius
    height_m : float
        Cylinder height
    density_g_cm3 : float
        Average density
    alpha_log : float
        Locked density-sector coupling (dimensionless)
    beta_geom : float
        Locked geometric coupling (dimensionless)

    Returns
    -------
    phi : float
        Dimensionless scalar field value
    screening : float
        Screening suppression factor (0-1)
    """
    screen = screening_factor(density_g_cm3, RHO_C)

    # Density-sector contribution
    # phi_rho = alpha_log * ln(rho / rho_c) * screening
    phi_rho = alpha_log * np.log(density_g_cm3 / RHO_C) * screen

    # Mass-sector contribution (geometric)
    # phi_mass = beta_geom * ln(M / M_ref)
    M_REF = 1.0e18  # kg
    phi_mass = beta_geom * np.log(total_mass_kg / M_REF)

    phi = phi_rho + phi_mass

    return float(phi), float(screen)


def solve_scalar_field_uniform_density(rho_kg_m3, radius_m, height_m,
                                       alpha_log=ALPHA_LOG,
                                       beta_geom=BETA_GEOM):
    """Cross-check using density-based mass estimate."""
    density_g_cm3 = rho_kg_m3 / 1000.0
    total_mass_kg = np.pi * radius_m**2 * height_m * rho_kg_m3
    return solve_scalar_field_cylinder(
        total_mass_kg, radius_m, height_m, density_g_cm3,
        alpha_log, beta_geom
    )


def compute_temporal_shear_from_mass_gradient(
    phi, mass_kg, density_g_cm3, radius_m, height_m,
    alpha_log=ALPHA_LOG, beta_geom=BETA_GEOM
):
    """
    Compute Temporal Shear magnitude from the spatial gradient of phi.

    For the logarithmic model, the gradient scales as:
        |grad phi| ~ |phi| / L_char
    where L_char is the characteristic length scale of the mass
    distribution (cylinder radius).
    """
    L_char = radius_m
    grad_phi = phi / L_char

    from . import conformal_scaling as tep_cs
    a = tep_cs.conformal_factor(phi)
    sigma = (2.0 * tep_const.BETA_CONF / a) * grad_phi

    return float(sigma), float(grad_phi), float(L_char)
