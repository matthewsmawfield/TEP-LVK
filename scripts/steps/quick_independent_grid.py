#!/usr/bin/env python3
"""Quick grid search on independent-only events to get primary H0 values."""

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

from core import constants as tep_const

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    from scipy.integrate import quad
    def E_inv(zp):
        return 1.0 / math.sqrt(OmegaM * (1 + zp)**3 + OmegaL)
    integral, _ = quad(E_inv, 0, z)
    c_over_H0 = 299792.458 / H0
    return c_over_H0 * (1 + z) * integral

def _event_chi2(evt, dl_model_func):
    dl_obs = evt["d_L_GR_Mpc"]
    sigma = evt.get("d_L_frac_uncertainty", 0.15) * dl_obs
    z_post = evt.get("redshift_posterior")
    if z_post:
        log_terms = []
        for sample in z_post:
            z = sample["redshift"]
            w = sample["weight"]
            if w <= 0:
                continue
            dl_model = dl_model_func(z)
            chi2_term = -0.5 * ((dl_obs - dl_model) / sigma) ** 2
            log_terms.append(np.log(w) + chi2_term)
        if not log_terms:
            return 1e6
        return -2.0 * float(np.logaddexp.reduce(log_terms))
    else:
        z = evt["redshift"]
        dl_model = dl_model_func(z)
        return ((dl_obs - dl_model) / sigma) ** 2

def main():
    tep_dl_data = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")
    events_all = [e for e in tep_dl_data.get("events", [])
                  if e.get("d_L_GR_Mpc") is not None and
                     (e.get("redshift") is not None or e.get("redshift_posterior") is not None)]
    events = [e for e in events_all if e.get("quality") == "independent"]
    print(f"Independent events: {len(events)}")

    def chi2_lcdm(H0):
        return sum(_event_chi2(evt, lambda z: dL_LCDM(z, H0)) for evt in events)

    H0_grid = np.linspace(40.0, 120.0, 401)
    chi2_lcdm_vals = [chi2_lcdm(H0) for H0 in H0_grid]
    H0_best_lcdm = float(H0_grid[np.argmin(chi2_lcdm_vals)])
    chi2_min_lcdm = float(min(chi2_lcdm_vals))

    BETA_LAB = tep_const.BETA_A
    PHI_0_LAB = 0.013
    N_LAB = 1.0

    def chi2_tep_fixed(H0):
        chi2 = 0.0
        for evt in events:
            def _dl_tep(z):
                dl_lcdm = dL_LCDM(z, H0)
                phi_z = PHI_0_LAB * ((1.0 + z) ** N_LAB - 1.0)
                a_z = math.exp(BETA_LAB * phi_z)
                return a_z * dl_lcdm
            chi2 += _event_chi2(evt, _dl_tep)
        return chi2

    chi2_tep_fixed_vals = [chi2_tep_fixed(H0) for H0 in H0_grid]
    H0_best_tep_fixed = float(H0_grid[np.argmin(chi2_tep_fixed_vals)])
    chi2_min_tep_fixed = float(min(chi2_tep_fixed_vals))

    delta_chi2 = chi2_min_lcdm - chi2_min_tep_fixed
    print(f"ΛCDM H0: {H0_best_lcdm:.2f}, chi2={chi2_min_lcdm:.3f}")
    print(f"TEP fixed H0: {H0_best_tep_fixed:.2f}, chi2={chi2_min_tep_fixed:.3f}")
    print(f"Δchi2 (ΛCDM - TEP): {delta_chi2:+.3f}")

if __name__ == "__main__":
    main()
