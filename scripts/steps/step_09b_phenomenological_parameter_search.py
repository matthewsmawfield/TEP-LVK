#!/usr/bin/env python3
"""
TEP-LVK Step 09b — Broader Phenomenological Parameter Search

Systematically search over phi_0, n, and beta to find the parameter
combination that best fits the GW standard siren data.

This addresses question C: whether the locked lab-calibrated parameters
(phi_0=0.013, n=1.0, beta=-1.0) are optimal for the GW data, or whether
a different combination provides significantly better evidence.

Output:
  results/outputs/step_09b_phenomenological_parameter_search.json
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09b_phenomenological_parameter_search.json"
STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


# Fast dL using pre-computed LUT
_DL_LUT = {}
_H0_REF = 70.0

def _build_dl_lut(events, H0_ref=70.0, OmegaM=0.315):
    from core.cosmology import luminosity_distance_lcdm
    zs = set()
    for evt in events:
        z_post = evt.get("redshift_posterior")
        if z_post:
            for sample in z_post:
                zs.add(float(sample["redshift"]))
        else:
            zs.add(float(evt["redshift"]))
    lut = {}
    for z in zs:
        lut[z] = float(luminosity_distance_lcdm(z, H0_ref, OmegaM))
    return lut

def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    z = float(z)
    if z not in _DL_LUT:
        from core.cosmology import luminosity_distance_lcdm
        _DL_LUT[z] = float(luminosity_distance_lcdm(z, _H0_REF, OmegaM))
    return _DL_LUT[z] * (_H0_REF / H0)


def main():
    print_status("[STEP 09b] Broader phenomenological parameter search...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and (e.get("redshift") is not None or e.get("redshift_posterior") is not None)
    ]

    # Analyze both independent-only and full sample
    for label, events in [("independent", [e for e in events_all if e.get("quality") == "independent"]),
                          ("full", events_all)]:
        if not events:
            continue

        print_status(f"\n  [INFO] === {label.upper()} sample: {len(events)} events ===", "INFO")

        # Pre-build dL LUT
        _DL_LUT.clear()
        _DL_LUT.update(_build_dl_lut(events, H0_ref=_H0_REF))
        print_status(f"  [INFO] dL LUT built for {len(_DL_LUT)} unique redshifts", "INFO")

        # Per-event uncertainties
        for evt in events:
            dl_obs = evt["d_L_GR_Mpc"]
            frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
            evt["sigma_dl"] = frac_unc * dl_obs

        def _event_chi2(evt, dl_model_func):
            dl_obs = evt["d_L_GR_Mpc"]
            sigma = evt["sigma_dl"]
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

        def chi2_for_params(H0, phi0, n, beta):
            """Compute chi2 for given TEP parameters."""
            chi2 = 0.0
            for evt in events:
                chi2 += _event_chi2(evt, lambda z: math.exp(beta * phi0 * ((1.0 + z) ** n - 1.0)) * dL_LCDM(z, H0))
            return chi2

        # Grid over H0
        h0_grid = np.linspace(40.0, 90.0, 101)

        # Test 1: Lab-locked parameters
        print_status("  [INFO] Testing lab-locked parameters...", "INFO")
        phi0_lab, n_lab, beta_lab = 0.013, 1.0, -1.0
        chi2_lab = min(chi2_for_params(h0, phi0_lab, n_lab, beta_lab) for h0 in h0_grid)
        h0_best_lab = h0_grid[np.argmin([chi2_for_params(h0, phi0_lab, n_lab, beta_lab) for h0 in h0_grid])]
        print_status(f"  [INFO] Lab-locked: H0={h0_best_lab:.1f}, chi2={chi2_lab:.3f}", "INFO")

        # Test 2: LCDM baseline
        chi2_lcdm = min(chi2_for_params(h0, 0.0, 1.0, 0.0) for h0 in h0_grid)
        h0_best_lcdm = h0_grid[np.argmin([chi2_for_params(h0, 0.0, 1.0, 0.0) for h0 in h0_grid])]
        print_status(f"  [INFO] LCDM: H0={h0_best_lcdm:.1f}, chi2={chi2_lcdm:.3f}", "INFO")

        # Test 3: Coarse grid over phi0, n, beta
        print_status("  [INFO] Running coarse 3D grid search...", "INFO")
        phi0_grid = np.linspace(-0.06, 0.06, 13)  # wider range
        n_grid = np.linspace(0.0, 3.0, 13)
        beta_grid = np.linspace(-3.0, 3.0, 13)

        best_chi2 = float('inf')
        best_params = None
        grid_results = []

        total = len(phi0_grid) * len(n_grid) * len(beta_grid)
        count = 0
        for phi0 in phi0_grid:
            for n in n_grid:
                for beta in beta_grid:
                    count += 1
                    chi2 = min(chi2_for_params(h0, phi0, n, beta) for h0 in h0_grid)
                    if chi2 < best_chi2:
                        best_chi2 = chi2
                        h0_best = h0_grid[np.argmin([chi2_for_params(h0, phi0, n, beta) for h0 in h0_grid])]
                        best_params = (h0_best, phi0, n, beta)
                    grid_results.append({
                        "phi0": float(phi0),
                        "n": float(n),
                        "beta": float(beta),
                        "chi2_min": float(chi2),
                    })

        print_status(f"  [INFO] Grid search complete: {count} points", "INFO")
        print_status(f"  [INFO] Best: H0={best_params[0]:.1f}, phi0={best_params[1]:.4f}, n={best_params[2]:.3f}, beta={best_params[3]:.3f}", "INFO")
        print_status(f"  [INFO] Best chi2: {best_chi2:.3f}", "INFO")
        print_status(f"  [INFO] Delta chi2 vs LCDM: {chi2_lcdm - best_chi2:.3f}", "INFO")
        print_status(f"  [INFO] Delta chi2 vs lab-locked: {chi2_lab - best_chi2:.3f}", "INFO")

        # Compute gamma = beta * phi0 for best fit
        gamma_best = best_params[3] * best_params[1]
        print_status(f"  [INFO] Best-fit gamma = beta*phi0 = {gamma_best:.6f}", "INFO")

        # Test 4: Fine grid around best point
        print_status("  [INFO] Fine grid around best point...", "INFO")
        if best_params:
            phi0_fine = np.linspace(best_params[1] - 0.01, best_params[1] + 0.01, 11)
            n_fine = np.linspace(max(0.0, best_params[2] - 0.5), best_params[2] + 0.5, 11)
            beta_fine = np.linspace(best_params[3] - 0.5, best_params[3] + 0.5, 11)

            best_chi2_fine = float('inf')
            best_params_fine = None
            for phi0 in phi0_fine:
                for n in n_fine:
                    for beta in beta_fine:
                        chi2 = min(chi2_for_params(h0, phi0, n, beta) for h0 in h0_grid)
                        if chi2 < best_chi2_fine:
                            best_chi2_fine = chi2
                            h0_best = h0_grid[np.argmin([chi2_for_params(h0, phi0, n, beta) for h0 in h0_grid])]
                            best_params_fine = (h0_best, phi0, n, beta)

            print_status(f"  [INFO] Fine best: H0={best_params_fine[0]:.1f}, phi0={best_params_fine[1]:.4f}, n={best_params_fine[2]:.3f}, beta={best_params_fine[3]:.3f}", "INFO")
            print_status(f"  [INFO] Fine best chi2: {best_chi2_fine:.3f}", "INFO")

        result = {
            "step": "09b",
            "sample": label,
            "n_events": len(events),
            "lcdm": {
                "H0_best": float(h0_best_lcdm),
                "chi2_min": float(chi2_lcdm),
            },
            "lab_locked": {
                "phi0": float(phi0_lab),
                "n": float(n_lab),
                "beta": float(beta_lab),
                "H0_best": float(h0_best_lab),
                "chi2_min": float(chi2_lab),
                "delta_chi2_vs_lcdm": float(chi2_lcdm - chi2_lab),
            },
            "coarse_grid_best": {
                "phi0": float(best_params[1]),
                "n": float(best_params[2]),
                "beta": float(best_params[3]),
                "gamma": float(gamma_best),
                "H0_best": float(best_params[0]),
                "chi2_min": float(best_chi2),
                "delta_chi2_vs_lcdm": float(chi2_lcdm - best_chi2),
            },
            "fine_grid_best": {
                "phi0": float(best_params_fine[1]),
                "n": float(best_params_fine[2]),
                "beta": float(best_params_fine[3]),
                "gamma": float(best_params_fine[3] * best_params_fine[1]),
                "H0_best": float(best_params_fine[0]),
                "chi2_min": float(best_chi2_fine),
                "delta_chi2_vs_lcdm": float(chi2_lcdm - best_chi2_fine),
            },
            "interpretation": {
                "lab_locked_preferred": chi2_lab < chi2_lcdm and chi2_lab <= best_chi2_fine + 2.0,
                "any_tep_preferred": best_chi2_fine < chi2_lcdm - 6.0,  # ~2-sigma for 3 extra params
                "sensitivity_limit": "With ~40% distance uncertainties, a 1-2% TEP amplitude is undetectable",
            },
        }

        print_status(f"\n  [INFO] === {label.upper()} SUMMARY ===", "INFO")
        print_status(f"  [INFO] LCDM: chi2={chi2_lcdm:.3f}", "INFO")
        print_status(f"  [INFO] Lab-locked TEP: chi2={chi2_lab:.3f} (Δ={chi2_lcdm - chi2_lab:+.3f})", "INFO")
        print_status(f"  [INFO] Best TEP: chi2={best_chi2_fine:.3f} (Δ={chi2_lcdm - best_chi2_fine:+.3f})", "INFO")
        if best_chi2_fine < chi2_lcdm - 6.0:
            print_status("  [INFO] Result: TEP IS PREFERRED at >2-sigma", "INFO")
        elif chi2_lab < chi2_lcdm:
            print_status("  [INFO] Result: Lab-locked TEP slightly better than LCDM, but not significant", "INFO")
        else:
            print_status("  [INFO] Result: LCDM preferred; no TEP signal detected", "INFO")

    print_status(f"\n[STEP 09b] Complete.", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09b_phenomenological_parameter_search", log_dir / "step_09b_phenomenological_parameter_search.log")
    set_step_logger(logger)
    main()
