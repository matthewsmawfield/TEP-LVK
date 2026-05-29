#!/usr/bin/env python3
"""
TEP Core Constants

Phenomenological parameters for the Temporal Equivalence Principle (TEP)
as applied to precision metrology (NIST) and gravitational-wave cosmology (LVK).
"""

import numpy as np

# =============================================================================
# PHYSICAL CONSTANTS (CODATA 2018)
# =============================================================================
G_NEWTON = 6.67430e-11       # m^3 kg^-1 s^-2
C_LIGHT = 299792458.0        # m s^-1
M_PLANCK = 2.176434e-8       # kg (reduced Planck mass in SI)
M_SUN = 1.98847e30           # kg
MPC_TO_M = 3.08567758e22     # m

# =============================================================================
# TEP UNIVERSAL PARAMETERS
# =============================================================================

# Conformal coupling strength (beta in A(phi) = exp(2*beta*phi/M_pl))
BETA_CONF = 1.0              # Dimensionless conformal coupling

# Phenomenological saturation density for Temporal Topology screening.
# When local density approaches rho_c, the scalar field saturates and
# A(phi) -> 1, suppressing TEP effects.
RHO_C = 20.0                 # g cm^-3

# Coherence length for lab-scale scalar field
LAB_COHERENCE_LENGTH_M = 50000.0  # 50 km crustal column

# =============================================================================
# SCREENING MODEL
# =============================================================================

def screening_factor(rho_local_g_cm3, rho_c=RHO_C):
    """
    Continuous Temporal Topology suppression factor.

    When rho_local << rho_c: suppression -> 1 (full TEP effect)
    When rho_local -> rho_c: suppression -> 0.5 (transition)
    When rho_local >> rho_c: suppression -> 0 (saturated, A -> 1)
    """
    x = np.log10(rho_local_g_cm3 / rho_c) / 0.5
    return 1.0 / (1.0 + np.exp(x))
