#!/usr/bin/env python3
"""
TEP-LVK shared distance-error budget.

The standard-siren likelihood previously used a single symmetric
sigma = frac_unc * d_L. This module supplies the corrected per-event
uncertainty:

    sigma^2 = sigma_GW(side-aware split-normal)^2
            + sigma_pec^2   (peculiar-velocity distance error)
            + sigma_lens^2  (weak-lensing magnification scatter)

GWOSC `luminosity_distance_lower/upper` are SIGNED deviations from the
reported central value (lower is negative). `asymmetric_fracs` handles
both the signed-deviation and absolute-bound conventions.
"""

import math

import numpy as np

from core import constants as tep_const

# Fallback fractional GW distance uncertainty when no GWOSC bounds exist.
FRAC_UNC_DEFAULT = 0.15


def asymmetric_fracs(dl, dl_lower, dl_upper):
    """
    Return (frac_down, frac_up) fractional lower/upper GW distance errors.

    Handles two conventions:
      - signed deviations from dl (GWOSC): dl_lower < 0 < dl_upper
      - absolute bounds: 0 < dl_lower < dl < dl_upper

    Returns (None, None) when bounds are unusable.
    """
    if dl is None or dl <= 0:
        return None, None
    if dl_lower is not None and dl_upper is not None:
        if dl_lower < 0 or dl_upper < dl:
            # signed deviations (lower negative) or absolute bounds
            down = abs(dl_lower) if dl_lower < 0 else (dl - dl_lower)
            up = abs(dl_upper) if dl_upper > dl else dl_upper
            if down > 0 and up > 0:
                return down / dl, up / dl
            if down > 0:
                return down / dl, down / dl
            if up > 0:
                return up / dl, up / dl
        else:
            # absolute bounds with lower > 0
            down = dl - dl_lower
            up = dl_upper - dl
            if down > 0 and up > 0:
                return down / dl, up / dl
    return None, None


def gw_sigma(dl_obs, dl_model, frac_down, frac_up, frac_unc=None):
    """
    Side-aware GW distance sigma in Mpc. Uses the asymmetric bound on the
    side of the residual: if dl_obs > dl_model the upper-side error applies.
    """
    resid = dl_obs - dl_model
    if frac_down is not None and frac_up is not None:
        frac = frac_up if resid > 0 else frac_down
    elif frac_unc is not None:
        frac = frac_unc
    else:
        frac = FRAC_UNC_DEFAULT
    return frac * dl_obs


def distance_sigma(dl_obs, dl_model, z, frac_down=None, frac_up=None,
                   frac_unc=None):
    """
    Total per-event distance sigma in Mpc: GW split-normal + peculiar
    velocity + weak-lensing scatter, in quadrature.
    """
    s_gw = gw_sigma(dl_obs, dl_model, frac_down, frac_up, frac_unc)
    z_eff = max(float(z), tep_const.PEC_Z_FLOOR) if z is not None else None
    s_pec = (
        tep_const.SIGMA_V_PEC_KM_S * dl_model / (299792.458 * z_eff)
        if z_eff is not None else 0.0
    )
    s_lens = (
        tep_const.LENSING_DL_FRAC_PER_Z * float(z) * dl_model
        if z is not None else 0.0
    )
    return math.sqrt(s_gw * s_gw + s_pec * s_pec + s_lens * s_lens)


def event_sigma_vec(evt, z_arr, dl_model_arr):
    """
    Vectorized distance_sigma over (z, dl_model) arrays — used inside MCMC
    log-likelihoods where scalar evaluation is the dominant cost.
    """
    dl_obs = evt["d_L_GR_Mpc"] if "d_L_GR_Mpc" in evt else evt["d_L_Mpc"]
    z_arr = np.asarray(z_arr, dtype=float)
    dl_model_arr = np.asarray(dl_model_arr, dtype=float)
    fd = evt.get("d_L_frac_lower")
    fu = evt.get("d_L_frac_upper")
    if fd is not None and fu is not None:
        frac = np.where(dl_obs > dl_model_arr, float(fu), float(fd))
    else:
        frac = float(evt.get("d_L_frac_uncertainty") or FRAC_UNC_DEFAULT)
    s_gw = frac * dl_obs
    z_eff = np.maximum(z_arr, tep_const.PEC_Z_FLOOR)
    s_pec = tep_const.SIGMA_V_PEC_KM_S * dl_model_arr / (299792.458 * z_eff)
    s_lens = tep_const.LENSING_DL_FRAC_PER_Z * z_arr * dl_model_arr
    return np.sqrt(s_gw * s_gw + s_pec * s_pec + s_lens * s_lens)


def event_sigmas(evt, z, dl_model):
    """
    Convenience wrapper reading standard event dict fields.
    """
    dl_obs = evt["d_L_GR_Mpc"] if "d_L_GR_Mpc" in evt else evt["d_L_Mpc"]
    return distance_sigma(
        dl_obs,
        dl_model,
        z,
        frac_down=evt.get("d_L_frac_lower"),
        frac_up=evt.get("d_L_frac_upper"),
        frac_unc=evt.get("d_L_frac_uncertainty"),
    )
