#!/usr/bin/env python3
"""
TEP Conformal Scaling

Computes the conformal factor A(phi) and Temporal Shear Sigma_mu
from the scalar field profile phi.
"""

import numpy as np
from . import constants as tep_const

BETA_CONF = tep_const.BETA_CONF
M_PLANCK = tep_const.M_PLANCK


def conformal_factor(phi, beta=BETA_CONF):
    """
    Compute conformal factor A(phi) = exp(2 * beta * phi).

    In the TEP framework, phi is dimensionless (measured in Planck-mass
    units: phi = phi_tilde / M_pl). The conformal factor relates the
    effective metric to the background metric.
    """
    return np.exp(2.0 * beta * phi)


def conformal_factor_small(phi, beta=BETA_CONF):
    """
    Linearized conformal factor for small phi:
    A(phi) ≈ 1 + 2*beta*phi
    """
    return 1.0 + 2.0 * beta * phi


def temporal_shear_from_scalar_field(phi, grad_phi, beta=BETA_CONF):
    """
    Compute Temporal Shear vector Sigma_mu = nabla_mu ln A(phi).

    Parameters
    ----------
    phi : float
        Scalar field value (dimensionless)
    grad_phi : array-like
        Spatial gradient of phi (components in m^-1)

    Returns
    -------
    sigma : ndarray
        Temporal Shear vector (same shape as grad_phi)
    magnitude : float
        |Sigma| in m^-1
    """
    a = conformal_factor(phi, beta)
    sigma = (2.0 * beta / a) * np.asarray(grad_phi)
    magnitude = float(np.linalg.norm(sigma))
    return sigma, magnitude


def effective_g(newton_g, phi, beta=BETA_CONF):
    """
    Effective gravitational constant under TEP.

    G_eff = G_N / A(phi)

    This convention means that larger phi (stronger scalar field)
    -> larger A(phi) -> smaller G_eff.
    """
    a = conformal_factor(phi, beta)
    return newton_g / a


def g_eff_variance(phi_1, phi_2, beta=BETA_CONF):
    """
    Predicted relative variance in G_eff between two sites.

    Delta_G / G = [G_eff(site_2) - G_eff(site_1)] / G_eff(site_1)
                = A(phi_1)/A(phi_2) - 1

    For small phi differences:
    Delta_G / G ≈ -2*beta*(phi_2 - phi_1)
    """
    a1 = conformal_factor(phi_1, beta)
    a2 = conformal_factor(phi_2, beta)
    return (a1 / a2) - 1.0
