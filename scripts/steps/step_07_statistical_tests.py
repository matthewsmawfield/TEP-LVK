#!/usr/bin/env python3
"""
TEP-LVK Step 07 — Statistical Tests

Perform model comparison between ΛCDM and TEP bi-metric
predictions using available GW data.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_07_statistical_tests.json"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def main():
    print_status("[STEP 07] Computing statistical tests...", "PROCESS")

    h0_data = load_json_safe(RESULTS_DIR / "step_06_h0_reconciliation.json")
    tep_dl = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")

    events = [e for e in tep_dl.get("events", [])
            if e.get("d_L_GR_Mpc") is not None and e.get("redshift") is not None] if tep_dl else []
    n_events = len(events)

    # Extract model comparison results from step 06
    lcdm_fit = h0_data.get("lcdm_fit", {}) if h0_data else {}
    tep_lab_fixed = h0_data.get("tep_lab_fixed_fit", {}) if h0_data else {}
    tep_joint = h0_data.get("tep_joint_fit", {}) if h0_data else {}
    model_comp = h0_data.get("model_comparison", {}) if h0_data else {}
    crosscheck = h0_data.get("lab_vs_cosmo_crosscheck", {}) if h0_data else {}

    chi2_lcdm = lcdm_fit.get("chi2_min")
    chi2_tep_fixed = tep_lab_fixed.get("chi2_min")
    chi2_tep_joint = tep_joint.get("chi2_min")
    h0_lcdm = lcdm_fit.get("best_fit_h0")
    h0_tep_fixed = tep_lab_fixed.get("best_fit_h0")
    h0_tep_joint = tep_joint.get("best_fit_h0")
    phi0_joint = tep_joint.get("best_fit_phi0")
    n_joint = tep_joint.get("best_fit_n")

    delta_chi2_fixed = model_comp.get("delta_chi2_lab_fixed")
    delta_chi2_joint = model_comp.get("delta_chi2_joint")

    # Degrees of freedom
    dof_lcdm = max(n_events - 1, 1)
    dof_tep_fixed = max(n_events - 1, 1)
    dof_tep_joint = max(n_events - 3, 1)

    # Reduced chi2
    red_chi2_lcdm = chi2_lcdm / dof_lcdm if chi2_lcdm else None
    red_chi2_tep_fixed = chi2_tep_fixed / dof_tep_fixed if chi2_tep_fixed else None
    red_chi2_tep_joint = chi2_tep_joint / dof_tep_joint if chi2_tep_joint else None

    # --- AIC / BIC with proper parameter counts ---
    # k = number of free parameters
    # ΛCDM: k=1 (H0)
    # TEP lab-fixed: k=1 (H0; phi_0 and n fixed)
    # TEP joint: k=4 (H0, phi_0, n, beta)
    k_lcdm = 1
    k_tep_fixed = 1
    k_tep_joint = 4

    lnN = np.log(n_events)

    # AIC = chi2 + 2k
    aic_lcdm = chi2_lcdm + 2 * k_lcdm if chi2_lcdm else None
    aic_tep_fixed = chi2_tep_fixed + 2 * k_tep_fixed if chi2_tep_fixed else None
    aic_tep_joint = chi2_tep_joint + 2 * k_tep_joint if chi2_tep_joint else None

    # BIC = chi2 + k * ln(N)
    bic_lcdm = chi2_lcdm + k_lcdm * lnN if chi2_lcdm else None
    bic_tep_fixed = chi2_tep_fixed + k_tep_fixed * lnN if chi2_tep_fixed else None
    bic_tep_joint = chi2_tep_joint + k_tep_joint * lnN if chi2_tep_joint else None

    delta_bic_fixed = bic_lcdm - bic_tep_fixed if (bic_lcdm and bic_tep_fixed) else None
    delta_bic_joint = bic_lcdm - bic_tep_joint if (bic_lcdm and bic_tep_joint) else None

    def evidence_string(delta_bic):
        if delta_bic is None:
            return "N/A"
        if delta_bic > 10:
            return "Very strong evidence for TEP"
        elif delta_bic > 6:
            return "Strong evidence for TEP"
        elif delta_bic > 2:
            return "Positive evidence for TEP"
        elif delta_bic < -10:
            return "Very strong evidence for ΛCDM"
        elif delta_bic < -6:
            return "Strong evidence for ΛCDM"
        elif delta_bic < -2:
            return "Positive evidence for ΛCDM"
        else:
            return "Inconclusive (|ΔBIC| < 2)"

    ev_fixed = evidence_string(delta_bic_fixed)
    ev_joint = evidence_string(delta_bic_joint)

    print_status(f"  [INFO] Events used: {n_events}", "INFO")
    print_status(f"  [INFO] ΛCDM:          H0={h0_lcdm:.2f}, chi2={chi2_lcdm:.3f}, red_chi2={red_chi2_lcdm:.3f}", "INFO")
    print_status(f"  [INFO] TEP lab-fixed:  H0={h0_tep_fixed:.2f}, chi2={chi2_tep_fixed:.3f}, red_chi2={red_chi2_tep_fixed:.3f}", "INFO")
    print_status(f"  [INFO] TEP joint:      H0={h0_tep_joint:.2f}, phi0={phi0_joint:.4f}, n={n_joint:.2f}, chi2={chi2_tep_joint:.3f}, red_chi2={red_chi2_tep_joint:.3f}", "INFO")
    print_status(f"  [INFO] Δchi2 (ΛCDM - TEP fixed): {delta_chi2_fixed:+.3f}", "INFO")
    print_status(f"  [INFO] Δchi2 (ΛCDM - TEP joint): {delta_chi2_joint:+.3f}", "INFO")
    print_status(f"  [INFO] ΔBIC  (ΛCDM - TEP fixed): {delta_bic_fixed:+.3f}  ({ev_fixed})", "INFO")
    print_status(f"  [INFO] ΔBIC  (ΛCDM - TEP joint): {delta_bic_joint:+.3f}  ({ev_joint})", "INFO")

    result = {
        "step": "07",
        "title": "Statistical Tests — Model Comparison",
        "status": "COMPLETE" if n_events > 0 else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "events_used": n_events,
        "goodness_of_fit": {
            "lcdm": {
                "chi2": chi2_lcdm,
                "reduced_chi2": red_chi2_lcdm,
                "best_fit_h0": h0_lcdm,
                "k": k_lcdm,
            },
            "tep_lab_fixed": {
                "chi2": chi2_tep_fixed,
                "reduced_chi2": red_chi2_tep_fixed,
                "best_fit_h0": h0_tep_fixed,
                "k": k_tep_fixed,
            },
            "tep_joint": {
                "chi2": chi2_tep_joint,
                "reduced_chi2": red_chi2_tep_joint,
                "best_fit_h0": h0_tep_joint,
                "best_fit_phi0": phi0_joint,
                "best_fit_n": n_joint,
                "k": k_tep_joint,
            },
        },
        "model_comparison": {
            "delta_chi2_lab_fixed": delta_chi2_fixed,
            "delta_chi2_joint": delta_chi2_joint,
            "delta_bic_lab_fixed": float(delta_bic_fixed) if delta_bic_fixed is not None else None,
            "delta_bic_joint": float(delta_bic_joint) if delta_bic_joint is not None else None,
            "evidence_lab_fixed": ev_fixed,
            "evidence_joint": ev_joint,
            "parameter_counts": {
                "lcdm": k_lcdm,
                "tep_lab_fixed": k_tep_fixed,
                "tep_joint": k_tep_joint,
            },
            "bic_penalty_note": (
                f"BIC penalty for extra parameters: TEP joint pays {k_tep_joint - k_lcdm} extra parameters "
                f"× ln(N={n_events}) = {(k_tep_joint - k_lcdm) * lnN:.2f} chi2 units. "
                "A model must improve chi2 by more than this to be preferred."
            ),
        },
        "lab_vs_cosmo_crosscheck": {
            "lab_phi0": crosscheck.get("lab_phi0"),
            "gw_fitted_phi0": crosscheck.get("gw_fitted_phi0"),
            "lab_n": crosscheck.get("lab_n"),
            "gw_fitted_n": crosscheck.get("gw_fitted_n"),
            "phi0_difference": crosscheck.get("phi0_difference"),
            "n_difference": crosscheck.get("n_difference"),
        },
        "implications": {
            "if_tep_preferred": (
                "Positive ΔBIC would indicate that the GW data prefer a distance-redshift "
                "relation with redshift-dependent conformal scaling, as predicted by TEP. "
                "This would be evidence for bi-metric propagation, not merely a different H0."
            ),
            "if_lcdm_preferred": (
                "Negative ΔBIC would constrain the amplitude of TEP cosmological scaling. "
                "The magnitude of the constraint depends on |ΔBIC|."
            ),
            "joint_fit_value": (
                "The joint fit tests whether GW data independently reproduce the lab-calibrated "
                "TEP parameters. Agreement validates cross-scale consistency; disagreement "
                "reveals either scale-dependent physics or a need to refine the model form."
            ),
        },
        "note": (
            "This is a frequentist model comparison (χ², AIC, BIC) with three models. "
            "The joint TEP fit has 3 free parameters (H0, phi_0, n) and incurs a BIC penalty "
            "of 2*ln(N) relative to ΛCDM. A full Bayesian analysis with posterior samples "
            "would provide Bayes factors and credible intervals on (phi_0, n, H0)."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 07] Complete. Output written to {OUTPUT}", "SUCCESS")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_07_statistical_tests", log_dir / "step_07_statistical_tests.log")
    set_step_logger(logger)
    main()