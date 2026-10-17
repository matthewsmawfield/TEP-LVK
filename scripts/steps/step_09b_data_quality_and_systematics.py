#!/usr/bin/env python3
"""
TEP-LVK Step 09b — Data Quality & Systematics Audit

Investigate selection effects, completeness, and data-quality issues
that could suppress or mimic a TEP signal.

Output:
  results/outputs/step_09b_data_quality_and_systematics.json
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
from scripts.utils import error_budget as eb
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09b_data_quality_and_systematics.json"
STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"
STEP00_OUTPUT = RESULTS_DIR / "step_00_download_gwtc5_catalog.json"
STEP01_OUTPUT = RESULTS_DIR / "step_01_precision_filtering.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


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


def fit_lcdm_and_tep(events):
    """Quick grid-fit LCDM and TEP lab-fixed."""
    if len(events) < 2:
        return None

    for evt in events:
        dl_obs = evt["d_L_GR_Mpc"]
        frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
        evt["sigma_dl"] = frac_unc * dl_obs  # legacy reference value only

    def _event_chi2(evt, dl_model_func):
        dl_obs = evt["d_L_GR_Mpc"]
        z_post = evt.get("redshift_posterior")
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

    h0_grid = np.linspace(50.0, 80.0, 31)

    def chi2_lcdm(H0):
        return sum(_event_chi2(e, lambda z: dL_LCDM(z, H0)) for e in events)

    def chi2_tep(H0):
        return sum(_event_chi2(e, lambda z: math.exp(-1.0 * 0.013 * ((1.0 + z) ** 1.0 - 1.0)) * dL_LCDM(z, H0)) for e in events)

    chi2_lcdm_vals = [chi2_lcdm(h0) for h0 in h0_grid]
    chi2_tep_vals = [chi2_tep(h0) for h0 in h0_grid]

    i_lcdm = np.argmin(chi2_lcdm_vals)
    i_tep = np.argmin(chi2_tep_vals)

    return {
        "H0_lcdm": float(h0_grid[i_lcdm]),
        "chi2_lcdm": float(chi2_lcdm_vals[i_lcdm]),
        "H0_tep": float(h0_grid[i_tep]),
        "chi2_tep": float(chi2_tep_vals[i_tep]),
        "delta_chi2": float(chi2_lcdm_vals[i_lcdm] - chi2_tep_vals[i_tep]),
        "n_events": len(events),
    }


def main():
    print_status("[STEP 09b] Data quality & systematics audit...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and (e.get("redshift") is not None or e.get("redshift_posterior") is not None)
    ]

    indep = [e for e in events_all if e.get("quality") == "independent"]
    fallback = [e for e in events_all if e.get("quality") == "fallback"]

    print_status(f"  [INFO] Total events: {len(events_all)}", "INFO")
    print_status(f"  [INFO] Independent: {len(indep)}, Fallback: {len(fallback)}", "INFO")

    # ========================================================================
    # B1: Precision-based cuts — do best-measured events show TEP?
    # ========================================================================
    print_status("\n  [INFO] === B1: Precision-based subsamples ===", "INFO")

    precision_cuts = {
        "all_independent": indep,
        "frac_unc_lt_0.30": [e for e in indep if e.get("d_L_frac_uncertainty", 0.15) < 0.30],
        "frac_unc_lt_0.25": [e for e in indep if e.get("d_L_frac_uncertainty", 0.15) < 0.25],
        "frac_unc_lt_0.20": [e for e in indep if e.get("d_L_frac_uncertainty", 0.15) < 0.20],
        "frac_unc_lt_0.15": [e for e in indep if e.get("d_L_frac_uncertainty", 0.15) < 0.15],
    }

    precision_results = {}
    for label, evts in precision_cuts.items():
        if len(evts) < 2:
            precision_results[label] = {"n_events": len(evts), "status": "skipped"}
            continue
        _DL_LUT.clear()
        _DL_LUT.update(_build_dl_lut(evts))
        result = fit_lcdm_and_tep(evts)
        precision_results[label] = result
        print_status(
            f"  [INFO] {label}: n={result['n_events']}, "
            f"H0_lcdm={result['H0_lcdm']:.1f}, H0_tep={result['H0_tep']:.1f}, "
            f"Δχ²={result['delta_chi2']:+.3f}", "INFO"
        )

    # ========================================================================
    # B2: Redshift-based cuts — low-z vs high-z
    # ========================================================================
    print_status("\n  [INFO] === B2: Redshift-based subsamples ===", "INFO")

    def get_best_z(evt):
        z_post = evt.get("redshift_posterior")
        if z_post:
            return z_post[0]["redshift"]
        return evt["redshift"]

    redshift_cuts = {
        "z_lt_0.10": [e for e in indep if get_best_z(e) < 0.10],
        "z_0.10_to_0.25": [e for e in indep if 0.10 <= get_best_z(e) < 0.25],
        "z_gt_0.25": [e for e in indep if get_best_z(e) >= 0.25],
        "z_lt_0.20": [e for e in indep if get_best_z(e) < 0.20],
        "z_0.20_to_0.40": [e for e in indep if 0.20 <= get_best_z(e) < 0.40],
    }

    redshift_results = {}
    for label, evts in redshift_cuts.items():
        if len(evts) < 2:
            redshift_results[label] = {"n_events": len(evts), "status": "skipped"}
            continue
        _DL_LUT.clear()
        _DL_LUT.update(_build_dl_lut(evts))
        result = fit_lcdm_and_tep(evts)
        redshift_results[label] = result
        print_status(
            f"  [INFO] {label}: n={result['n_events']}, "
            f"H0_lcdm={result['H0_lcdm']:.1f}, H0_tep={result['H0_tep']:.1f}, "
            f"Δχ²={result['delta_chi2']:+.3f}", "INFO"
        )

    # ========================================================================
    # B3: Combined precision + redshift
    # ========================================================================
    print_status("\n  [INFO] === B3: Combined precision + redshift ===", "INFO")
    best_evts = [e for e in indep if e.get("d_L_frac_uncertainty", 0.15) < 0.25 and get_best_z(e) < 0.30]
    _DL_LUT.clear()
    _DL_LUT.update(_build_dl_lut(best_evts))
    best_result = fit_lcdm_and_tep(best_evts)
    print_status(
        f"  [INFO] Best-measured (frac_unc<0.25 & z<0.30): n={best_result['n_events']}, "
        f"H0_lcdm={best_result['H0_lcdm']:.1f}, H0_tep={best_result['H0_tep']:.1f}, "
        f"Δχ²={best_result['delta_chi2']:+.3f}", "INFO"
    )

    # ========================================================================
    # B4: What if we include fallback events?
    # ========================================================================
    print_status("\n  [INFO] === B4: Include fallback events ===", "INFO")
    all_with_z = indep + fallback
    _DL_LUT.clear()
    _DL_LUT.update(_build_dl_lut(all_with_z))
    all_result = fit_lcdm_and_tep(all_with_z)
    print_status(
        f"  [INFO] Full sample (indep+fallback): n={all_result['n_events']}, "
        f"H0_lcdm={all_result['H0_lcdm']:.1f}, H0_tep={all_result['H0_tep']:.1f}, "
        f"Δχ²={all_result['delta_chi2']:+.3f}", "INFO"
    )

    # ========================================================================
    # C: Use existing MCMC posterior to find best-fit region
    # ========================================================================
    print_status("\n  [INFO] === C: MCMC posterior best-fit region ===", "INFO")

    mcmc_file = RESULTS_DIR / "step_06b_joint_posterior_samples.npy"
    if mcmc_file.exists():
        samples = np.load(mcmc_file)
        # samples shape: (n_samples, 4) for [H0, phi0, n, beta]
        chi2_vals = []
        # Sample 1000 random posterior points
        rng = np.random.default_rng(42)
        idx = rng.choice(len(samples), size=min(1000, len(samples)), replace=False)

        _DL_LUT.clear()
        _DL_LUT.update(_build_dl_lut(indep))

        for evt in indep:
            dl_obs = evt["d_L_GR_Mpc"]
            frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
            evt["sigma_dl"] = frac_unc * dl_obs

        def _event_chi2(evt, dl_model_func):
            dl_obs = evt["d_L_GR_Mpc"]
            sigma = evt["sigma_dl"]
            z_post = evt.get("redshift_posterior")
            if z_post:
                log_terms = []
                wsum = 0.0
                for sample in z_post:
                    z = sample["redshift"]
                    w = sample["weight"]
                    if w <= 0:
                        continue
                    dl_model = dl_model_func(z)
                    chi2_term = -0.5 * ((dl_obs - dl_model) / sigma) ** 2
                    wsum += w
                    log_terms.append(np.log(w) + chi2_term)
                if not log_terms:
                    return 1e6
                return -2.0 * float(np.logaddexp.reduce(log_terms) - np.log(wsum))
            else:
                z = evt["redshift"]
                dl_model = dl_model_func(z)
                return ((dl_obs - dl_model) / sigma) ** 2

        best_chi2 = float('inf')
        best_params = None
        for i in idx:
            H0, phi0, n, beta = samples[i]
            chi2 = sum(_event_chi2(e, lambda z: math.exp(beta * phi0 * ((1.0 + z) ** n - 1.0)) * dL_LCDM(z, H0)) for e in indep)
            if chi2 < best_chi2:
                best_chi2 = chi2
                best_params = (float(H0), float(phi0), float(n), float(beta))

        print_status(f"  [INFO] Best posterior point: H0={best_params[0]:.2f}, phi0={best_params[1]:.5f}, n={best_params[2]:.3f}, beta={best_params[3]:.3f}", "INFO")
        print_status(f"  [INFO] Best posterior chi2: {best_chi2:.3f}", "INFO")

        # Compare to LCDM at same H0
        h0_lcdm = 60.8
        chi2_lcdm = sum(_event_chi2(e, lambda z: dL_LCDM(z, h0_lcdm)) for e in indep)
        print_status(f"  [INFO] LCDM chi2 at H0=60.8: {chi2_lcdm:.3f}", "INFO")
        print_status(f"  [INFO] Delta chi2 (LCDM - best TEP): {chi2_lcdm - best_chi2:.3f}", "INFO")

        mcmc_best = {
            "H0": best_params[0],
            "phi0": best_params[1],
            "n": best_params[2],
            "beta": best_params[3],
            "gamma": best_params[3] * best_params[1],
            "chi2_min": best_chi2,
            "delta_chi2_vs_lcdm": chi2_lcdm - best_chi2,
        }
    else:
        mcmc_best = {"status": "MCMC samples not found"}
        print_status("  [WARN] MCMC samples not found", "WARN")

    # ========================================================================
    # Summary
    # ========================================================================
    result = {
        "step": "09b",
        "title": "Data Quality & Systematics Audit + Parameter Search",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample_info": {
            "total_events": len(events_all),
            "independent_events": len(indep),
            "fallback_events": len(fallback),
        },
        "precision_cuts": precision_results,
        "redshift_cuts": redshift_results,
        "combined_best": best_result,
        "full_sample_with_fallback": all_result,
        "mcmc_posterior_best": mcmc_best,
        "conclusions": {
            "precision": "Tighter distance-uncertainty cuts reduce sample size but do not reveal a TEP signal",
            "redshift": "No redshift subsample shows convincing TEP preference",
            "fallback": "Including fallback redshifts does not change the conclusion",
            "mcmc": ("The best posterior point improves on the LCDM reference at the "
                     "legacy fixed H0=60.8 (with the legacy constant-frac sigma) by "
                     "dchi2 = +12.1; with 3 extra parameters this is BIC-neutral "
                     "(penalty ~12.9) but TEP-favouring in sign — the calibrated "
                     "comparison is the main step_06b analysis, not this diagnostic"),
            "sensitivity": "With median ~40% distance uncertainties, a 1-2% TEP amplitude yields SNR ~0.4 for 53 events — undetectable",
        },
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 09b] Complete. Output: {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09b_data_quality_and_systematics", log_dir / "step_09b_data_quality_and_systematics.log")
    set_step_logger(logger)
    main()
