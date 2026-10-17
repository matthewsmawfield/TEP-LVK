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

def _event_chi2(evt, dl_model_func, posterior_key="redshift_posterior"):
    from scripts.utils import error_budget as eb
    dl_obs = evt["d_L_GR_Mpc"]
    z_post = evt.get(posterior_key)
    if z_post:
        log_terms = []
        wsum = 0.0
        for sample in z_post:
            z = sample["redshift"]
            w = sample["weight"]
            if w <= 0:
                continue
            dl_model = dl_model_func(z)
            sigma = eb.event_sigmas(evt, z, dl_model)
            chi2_term = -0.5 * ((dl_obs - dl_model) / sigma) ** 2 - np.log(sigma)
            wsum += w
            log_terms.append(np.log(w) + chi2_term)
        if not log_terms:
            return 1e6
        return -2.0 * float(np.logaddexp.reduce(log_terms) - np.log(wsum))
    else:
        z = evt["redshift"]
        dl_model = dl_model_func(z)
        sigma = eb.event_sigmas(evt, z, dl_model)
        return ((dl_obs - dl_model) / sigma) ** 2 + 2.0 * math.log(sigma)

def main():
    tep_dl_data = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")
    events_all = [e for e in tep_dl_data.get("events", [])
                  if e.get("d_L_GR_Mpc") is not None and
                     (e.get("redshift") is not None or e.get("redshift_posterior") is not None)]
    events = [e for e in events_all if e.get("quality") == "independent"]
    print(f"Independent events: {len(events)}")

    H0_grid = np.linspace(40.0, 120.0, 401)
    for posterior_key in ("redshift_posterior", "redshift_posterior_sky"):
        def chi2_lcdm(H0):
            return sum(_event_chi2(evt, lambda z: dL_LCDM(z, H0),
                                   posterior_key) for evt in events)

        def chi2_tep_fixed(H0):
            def _dl_tep(z):
                return dL_LCDM(z, H0) * math.exp(
                    tep_const.BETA_A * 0.013 * z)
            return sum(_event_chi2(evt, _dl_tep, posterior_key)
                       for evt in events)

        chi2_lcdm_vals = [chi2_lcdm(H0) for H0 in H0_grid]
        chi2_tep_vals = [chi2_tep_fixed(H0) for H0 in H0_grid]
        i0, i1 = int(np.argmin(chi2_lcdm_vals)), int(np.argmin(chi2_tep_vals))
        print(f"{posterior_key}: LCDM H0={H0_grid[i0]:.2f} "
              f"chi2={chi2_lcdm_vals[i0]:.3f}; "
              f"TEP H0={H0_grid[i1]:.2f} chi2={chi2_tep_vals[i1]:.3f}; "
              f"delta={chi2_lcdm_vals[i0]-chi2_tep_vals[i1]:+.3f}")

if __name__ == "__main__":
    main()
