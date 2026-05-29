#!/usr/bin/env python3
"""
TEP Cosmological Distance Models

Provides the luminosity-distance--redshift relation for two competing
hypotheses, used by the standard-siren analysis:

  1. Standard FLRW / LambdaCDM:
         d_L^LCDM(z; H0, Om) = (1+z) * (c/H0) * integral_0^z dz' / E(z')
         E(z) = sqrt(Om*(1+z)^3 + (1-Om))   (flat, OmegaL = 1 - Om)

  2. TEP bi-metric propagation:
         d_L^TEP(z; H0, Om, phi0, n, beta) = A(z) * d_L^LCDM(z; H0, Om)
         A(z) = exp(2 * beta * phi0 * (1+z)^n)

The TEP conformal factor A(z) multiplies the *GW-inferred* luminosity
distance relative to the electromagnetic (cosmological) distance, because
gravitational waves propagate through the conformally scaled metric.
For phi0 < 0 the GW distances are biased low relative to LambdaCDM and the
bias grows with redshift -- the non-degenerate signature that distinguishes
TEP from a simple shift in H0.

Conventions
-----------
* H0 in km/s/Mpc, distances in Mpc.
* Redshift z is the *cosmological* (CMB-frame, Hubble-flow) redshift,
  obtained independently of the GW distance (spectroscopy or galaxy
  catalogue). It is never derived from d_L.
"""

import numpy as np
from scipy.integrate import quad

C_KM_S = 299792.458  # speed of light, km/s


def E_of_z(z, Om=0.315):
    """Dimensionless Hubble parameter E(z) = H(z)/H0 for a flat universe."""
    return np.sqrt(Om * (1.0 + z) ** 3 + (1.0 - Om))


def comoving_distance(z, H0, Om=0.315):
    """Line-of-sight comoving distance D_C(z) in Mpc (scalar z)."""
    integral, _ = quad(lambda zp: 1.0 / E_of_z(zp, Om), 0.0, z)
    return (C_KM_S / H0) * integral


def luminosity_distance_lcdm(z, H0, Om=0.315):
    """
    LambdaCDM luminosity distance in Mpc for a flat universe.

    Accepts scalar or array-like z. Uses an adaptive quadrature for the
    comoving integral, vectorised over the input.
    """
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    dc = np.array([comoving_distance(zi, H0, Om) for zi in z_arr])
    dl = (1.0 + z_arr) * dc
    return dl if np.ndim(z) else float(dl[0])


def conformal_factor_z(z, phi0, n=1.0, beta=1.0):
    """
    TEP conformal factor A(z) = exp(2 * beta * phi0 * (1+z)^n).

    Accepts scalar or array-like z.
    """
    z_arr = np.asarray(z, dtype=float)
    return np.exp(2.0 * beta * phi0 * np.power(1.0 + z_arr, n))


def luminosity_distance_tep(z, H0, phi0, n=1.0, beta=1.0, Om=0.315):
    """
    TEP luminosity distance in Mpc: d_L^TEP = A(z) * d_L^LCDM.

    Accepts scalar or array-like z.
    """
    return conformal_factor_z(z, phi0, n, beta) * luminosity_distance_lcdm(z, H0, Om)


def redshift_at_distance(dl_target, H0, Om=0.315, z_max=3.0):
    """
    Invert the LambdaCDM d_L(z) relation to find z given d_L (Mpc).

    Used only for diagnostics / plotting limits, never to assign event
    redshifts in the likelihood.
    """
    from scipy.optimize import brentq
    f = lambda z: luminosity_distance_lcdm(z, H0, Om) - dl_target
    if f(1e-4) > 0:
        return 1e-4
    return brentq(f, 1e-4, z_max)
