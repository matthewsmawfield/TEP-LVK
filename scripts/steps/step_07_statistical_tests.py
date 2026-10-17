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

    # Load both secondary (full sample, step_06) and primary (independent-only, step_06b)
    h0_data_secondary = load_json_safe(RESULTS_DIR / "step_06_h0_reconciliation.json")
    h0_data_primary = load_json_safe(RESULTS_DIR / "step_06b_h0_reconciliation_independent.json")
    tep_dl = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")

    events = [e for e in tep_dl.get("events", [])
            if e.get("d_L_GR_Mpc") is not None and e.get("redshift") is not None] if tep_dl else []
    n_events = len(events)
    n_events_indep = sum(1 for e in events if e.get("quality") == "independent")

    def _compute_comparison(h0_data, n_ev, label):
        if not h0_data:
            return None
        lcdm_fit = h0_data.get("lcdm_fit", {})
        tep_lab_fixed = h0_data.get("tep_lab_fixed_fit", {})
        tep_joint = h0_data.get("tep_joint_fit", {})
        model_comp = h0_data.get("model_comparison", {})
        crosscheck = h0_data.get("lab_vs_cosmo_crosscheck", {})

        chi2_lcdm = lcdm_fit.get("chi2_min")
        chi2_tep_fixed = tep_lab_fixed.get("chi2_min")
        # Use the MAP minimum for the joint fit so BIC is evaluated at the
        # same best-fit point as delta_chi2_joint (the skewed posterior's
        # posterior-mean chi2 is not the best fit).
        chi2_tep_joint = tep_joint.get("map_chi2_min") or tep_joint.get("chi2_min")
        h0_lcdm = lcdm_fit.get("best_fit_h0")
        h0_tep_fixed = tep_lab_fixed.get("best_fit_h0")
        h0_tep_joint = tep_joint.get("best_fit_h0")

        delta_chi2_fixed = model_comp.get("delta_chi2_lab_fixed")
        delta_chi2_joint = model_comp.get("delta_chi2_joint")

        k_lcdm = 1
        k_tep_fixed = 1
        # Joint fit has 3 effective parameters: H0, n, and the product
        # C = beta*phi0. beta and phi0 are individually unconstrained in
        # the likelihood (they appear only as beta*phi0), so the effective
        # parameter count is 3, not 4.
        k_tep_joint = 3
        lnN = np.log(max(n_ev, 1))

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

        print_status(f"  [INFO] --- {label} ({n_ev} events) ---", "INFO")
        print_status(f"  [INFO] ΛCDM:          H0={h0_lcdm:.2f}, chi2={chi2_lcdm:.3f}", "INFO")
        print_status(f"  [INFO] TEP lab-fixed:  H0={h0_tep_fixed:.2f}, chi2={chi2_tep_fixed:.3f}", "INFO")
        print_status(f"  [INFO] TEP joint:      H0={h0_tep_joint:.2f}, chi2={chi2_tep_joint:.3f}", "INFO")
        print_status(f"  [INFO] Δchi2 (ΛCDM - TEP fixed): {delta_chi2_fixed:+.3f}", "INFO")
        print_status(f"  [INFO] Δchi2 (ΛCDM - TEP joint): {delta_chi2_joint:+.3f}", "INFO")
        print_status(f"  [INFO] ΔBIC  (ΛCDM - TEP fixed): {delta_bic_fixed:+.3f}  ({evidence_string(delta_bic_fixed)})", "INFO")
        print_status(f"  [INFO] ΔBIC  (ΛCDM - TEP joint): {delta_bic_joint:+.3f}  ({evidence_string(delta_bic_joint)})", "INFO")

        return {
            "events": n_ev,
            "lcdm": {"h0": h0_lcdm, "chi2": chi2_lcdm, "k": k_lcdm},
            "tep_lab_fixed": {"h0": h0_tep_fixed, "chi2": chi2_tep_fixed, "k": k_tep_fixed},
            "tep_joint": {"h0": h0_tep_joint, "chi2": chi2_tep_joint, "k": k_tep_joint,
                         "phi0": tep_joint.get("best_fit_phi0"), "n": tep_joint.get("best_fit_n")},
            "delta_chi2_lab_fixed": delta_chi2_fixed,
            "delta_chi2_joint": delta_chi2_joint,
            "delta_bic_lab_fixed": float(delta_bic_fixed) if delta_bic_fixed is not None else None,
            "delta_bic_joint": float(delta_bic_joint) if delta_bic_joint is not None else None,
            "bic_penalty": (k_tep_joint - k_lcdm) * lnN,
        }

    primary = _compute_comparison(h0_data_primary, n_events_indep, "PRIMARY (independent-only)")
    secondary = _compute_comparison(h0_data_secondary, n_events, "SECONDARY (full sample)")

    result = {
        "step": "07",
        "title": "Statistical Tests — Model Comparison",
        "status": "COMPLETE" if (primary or secondary) else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "events_total": n_events,
        "events_independent": n_events_indep,
        "primary_analysis": primary,
        "secondary_analysis": secondary,
        "delta_chi2_convention": "Δchi2 = chi2_ΛCDM - chi2_TEP (positive favors TEP)",
        "note": (
            "Primary analysis uses independent redshifts only (step_06b) to avoid ΛCDM circularity. "
            "Secondary analysis uses the full sample including GWOSC fallback redshifts (step_06). "
            "BIC penalty for TEP joint fit: Δk * ln(N) where Δk = 2 effective extra parameters "
            "(n and the product beta*phi0; beta and phi0 are degenerate in the likelihood)."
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