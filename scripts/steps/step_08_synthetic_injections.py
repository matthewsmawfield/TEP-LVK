#!/usr/bin/env python3
"""
TEP-LVK Step 08 — Synthetic Injection Test

Inject TEP-like conformal scaling into mock GW catalogs built from the real
event redshift/uncertainty structure, then fit ΛCDM, endpoint lab-fixed TEP,
and TEP-C0 lab-fixed to each.

This answers two questions:
1. Can the pipeline recover a known injected TEP signal?
2. What is the false-positive rate under ΛCDM (phi0 = 0)?

The mock distances preserve the real asymmetric uncertainty structure
(split-normal from step_03/04) so the test is faithful to the actual
measurement noise.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from core import constants as tep_const
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_08_synthetic_injections.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def main():
    print_status("[STEP 08] Running synthetic injection tests...", "PROCESS")

    tep_dl = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")
    h0_data = load_json_safe(RESULTS_DIR / "step_06_h0_reconciliation.json")

    if not tep_dl or not h0_data:
        print_status("  [FAIL] Step 04 and 06 outputs required.", "ERROR")
        sys.exit(1)

    events = [
        e for e in tep_dl.get("events", [])
        if e.get("d_L_GR_Mpc") is not None and e.get("redshift") is not None
    ]
    if len(events) < 3:
        print_status("  [WARN] Fewer than 3 events with d_L and redshift; test is underpowered.", "WARNING")

    z_arr = np.array([evt["redshift"] for evt in events], dtype=float)
    dl_obs_arr = np.array([evt["d_L_GR_Mpc"] for evt in events], dtype=float)
    frac_unc_arr = np.array([evt["d_L_frac_uncertainty"] for evt in events], dtype=float)
    frac_unc_lower_arr = np.array([
        evt.get("d_L_frac_uncertainty_lower") if evt.get("d_L_frac_uncertainty_lower") is not None else frac
        for evt, frac in zip(events, frac_unc_arr)
    ], dtype=float)
    frac_unc_upper_arr = np.array([
        evt.get("d_L_frac_uncertainty_upper") if evt.get("d_L_frac_uncertainty_upper") is not None else frac
        for evt, frac in zip(events, frac_unc_arr)
    ], dtype=float)
    sigma_dl_lower_arr = frac_unc_lower_arr * dl_obs_arr
    sigma_dl_upper_arr = frac_unc_upper_arr * dl_obs_arr
    zerr_arr = np.array([
        evt.get("redshift_err") if evt.get("redshift_err") is not None else 0.0
        for evt in events
    ], dtype=float)

    lcdm_basis = tep_cosmo.luminosity_distance_lcdm(z_arr, H0=1.0)
    dz = np.maximum(zerr_arr, 1e-5)
    z_lo = np.maximum(1e-8, z_arr - dz)
    z_hi = z_arr + dz
    lcdm_basis_prime = (
        tep_cosmo.luminosity_distance_lcdm(z_hi, H0=1.0)
        - tep_cosmo.luminosity_distance_lcdm(z_lo, H0=1.0)
    ) / (z_hi - z_lo)

    H0_true = float(h0_data.get("lcdm_fit", {}).get("best_fit_h0", 70.0))

    a_z = tep_cosmo.phenomenological_redshift_factor(
        z_arr, phi0=0.013, n=1.0, beta_A=tep_const.BETA_A
    )
    a_prime = tep_cosmo.conformal_factor_derivative(
        z_arr, phi0=0.013, n=1.0, beta_A=tep_const.BETA_A
    )
    c0_basis = tep_cosmo.luminosity_distance_tep_c0_jordan(
        z_arr, H0=1.0, phi0=0.013, n=1.0, beta_A=tep_const.BETA_A
    )
    c0_basis_prime = (
        tep_cosmo.luminosity_distance_tep_c0_jordan(
            z_hi, H0=1.0, phi0=0.013, n=1.0, beta_A=tep_const.BETA_A
        )
        - tep_cosmo.luminosity_distance_tep_c0_jordan(
            z_lo, H0=1.0, phi0=0.013, n=1.0, beta_A=tep_const.BETA_A
        )
    ) / (z_hi - z_lo)

    # Injection amplitudes: zero (null), half-strength, full lab convention, 2x
    phi0_injections = [0.0, -0.0065, 0.013, -0.026]
    n_inject = 500

    def chi2_for_mock(mock_dl, model, model_prime):
        sigma_z = np.abs(model_prime) * zerr_arr
        residual = mock_dl - model
        sigma_dl = np.where(residual >= 0.0, sigma_dl_lower_arr, sigma_dl_upper_arr)
        sigma = np.sqrt(sigma_dl**2 + sigma_z**2)
        return float(np.sum((residual / sigma) ** 2))

    def fit_lcdm_and_tep(mock_dl):
        """Grid-minimize LCDM, endpoint TEP, and C0 TEP chi2 for a mock distance array."""
        h0_grid = np.linspace(40.0, 100.0, 601)
        chi2_lcdm_vals = []
        chi2_tep_vals = []
        chi2_c0_vals = []
        for H0 in h0_grid:
            model_lcdm = lcdm_basis / H0
            model_prime_lcdm = lcdm_basis_prime / H0
            chi2_lcdm_vals.append(chi2_for_mock(mock_dl, model_lcdm, model_prime_lcdm))

            model_tep = a_z * lcdm_basis / H0
            model_prime_tep = (a_prime * lcdm_basis + a_z * lcdm_basis_prime) / H0
            chi2_tep_vals.append(chi2_for_mock(mock_dl, model_tep, model_prime_tep))

            chi2_c0_vals.append(
                chi2_for_mock(mock_dl, c0_basis / H0, c0_basis_prime / H0)
            )

        chi2_lcdm_vals = np.array(chi2_lcdm_vals)
        chi2_tep_vals = np.array(chi2_tep_vals)
        chi2_c0_vals = np.array(chi2_c0_vals)
        idx_lcdm = int(np.argmin(chi2_lcdm_vals))
        idx_tep = int(np.argmin(chi2_tep_vals))
        idx_c0 = int(np.argmin(chi2_c0_vals))
        return {
            "h0_lcdm": float(h0_grid[idx_lcdm]),
            "h0_tep": float(h0_grid[idx_tep]),
            "h0_tep_c0": float(h0_grid[idx_c0]),
            "chi2_lcdm": float(chi2_lcdm_vals[idx_lcdm]),
            "chi2_tep": float(chi2_tep_vals[idx_tep]),
            "chi2_tep_c0": float(chi2_c0_vals[idx_c0]),
            "delta_chi2_lcdm_minus_tep": float(chi2_lcdm_vals[idx_lcdm] - chi2_tep_vals[idx_tep]),
            "delta_chi2_lcdm_minus_tep_c0": float(chi2_lcdm_vals[idx_lcdm] - chi2_c0_vals[idx_c0]),
        }

    def generate_mock(injected_phi0, n=1.0, seed=55, model="endpoint"):
        rng = np.random.default_rng(seed)
        if model == "endpoint":
            true_dl = tep_cosmo.luminosity_distance_tep(
                z_arr, H0=H0_true, phi0=injected_phi0, n=n, beta_A=tep_const.BETA_A
            )
        elif model == "tep_c0":
            true_dl = tep_cosmo.luminosity_distance_tep_c0_jordan(
                z_arr, H0=H0_true, phi0=injected_phi0, n=n, beta_A=tep_const.BETA_A
            )
        else:
            raise ValueError(f"unknown injection model: {model}")
        # Split-normal noise from real asymmetric uncertainties
        noise = rng.normal(size=len(z_arr))
        mock_dl = np.where(
            noise < 0.0,
            true_dl + noise * sigma_dl_lower_arr,
            true_dl + noise * sigma_dl_upper_arr,
        )
        mock_dl = np.maximum(mock_dl, 1.0e-6)
        return mock_dl

    def summarize_injection(phi0_inj, injection_model):
        deltas = []
        deltas_c0 = []
        h0_lcdm_list = []
        h0_tep_list = []
        h0_c0_list = []
        for i in range(n_inject):
            mock_dl = generate_mock(phi0_inj, seed=55 + i, model=injection_model)
            fit = fit_lcdm_and_tep(mock_dl)
            deltas.append(fit["delta_chi2_lcdm_minus_tep"])
            deltas_c0.append(fit["delta_chi2_lcdm_minus_tep_c0"])
            h0_lcdm_list.append(fit["h0_lcdm"])
            h0_tep_list.append(fit["h0_tep"])
            h0_c0_list.append(fit["h0_tep_c0"])

        deltas = np.array(deltas)
        deltas_c0 = np.array(deltas_c0)
        h0_lcdm_arr = np.array(h0_lcdm_list)
        h0_tep_arr = np.array(h0_tep_list)
        h0_c0_arr = np.array(h0_c0_list)

        # TEP preferred if delta_chi2 > 2 (approx 90% CL threshold)
        tep_preferred = float(np.mean(deltas > 2.0))
        tep_preferred_weak = float(np.mean(deltas > 0.0))
        c0_preferred = float(np.mean(deltas_c0 > 2.0))
        c0_preferred_weak = float(np.mean(deltas_c0 > 0.0))
        h0_bias_tep = float(np.mean(h0_tep_arr - H0_true))
        h0_bias_c0 = float(np.mean(h0_c0_arr - H0_true))
        h0_bias_lcdm = float(np.mean(h0_lcdm_arr - H0_true))

        return {
            "injected_phi0": phi0_inj,
            "injection_model": injection_model,
            "n_mock": n_inject,
            "true_h0": H0_true,
            "fraction_tep_preferred_delta_chi2_gt_2": tep_preferred,
            "fraction_tep_preferred_by_sign": tep_preferred_weak,
            "fraction_tep_c0_preferred_delta_chi2_gt_2": c0_preferred,
            "fraction_tep_c0_preferred_by_sign": c0_preferred_weak,
            "median_delta_chi2": float(np.median(deltas)),
            "median_delta_chi2_c0": float(np.median(deltas_c0)),
            "delta_chi2_16_84": [
                float(np.percentile(deltas, 16)),
                float(np.percentile(deltas, 84)),
            ],
            "delta_chi2_c0_16_84": [
                float(np.percentile(deltas_c0, 16)),
                float(np.percentile(deltas_c0, 84)),
            ],
            "mean_h0_bias_lcdm": h0_bias_lcdm,
            "mean_h0_bias_tep": h0_bias_tep,
            "mean_h0_bias_tep_c0": h0_bias_c0,
            "h0_bias_tep_16_84": [
                float(np.percentile(h0_tep_arr - H0_true, 16)),
                float(np.percentile(h0_tep_arr - H0_true, 84)),
            ],
            "h0_bias_tep_c0_16_84": [
                float(np.percentile(h0_c0_arr - H0_true, 16)),
                float(np.percentile(h0_c0_arr - H0_true, 84)),
            ],
            "false_positive_rate_at_phi0_0": (
                float(np.mean(deltas > 2.0)) if phi0_inj == 0.0 else None
            ),
            "false_positive_rate_c0_at_phi0_0": (
                float(np.mean(deltas_c0 > 2.0)) if phi0_inj == 0.0 else None
            ),
        }

    injection_results = {
        "endpoint_injected": {
            str(phi0_inj): summarize_injection(phi0_inj, "endpoint")
            for phi0_inj in phi0_injections
        },
        "tep_c0_injected": {
            str(phi0_inj): summarize_injection(phi0_inj, "tep_c0")
            for phi0_inj in phi0_injections
        },
    }

    print_status(f"  [INFO] Synthetic injection tests complete for {len(phi0_injections)} amplitudes", "INFO")
    print_status(
        f"  [INFO] Null (phi0=0) false-positive rate (Δχ²>2): "
        f"{injection_results['endpoint_injected']['0.0']['fraction_tep_preferred_delta_chi2_gt_2']:.3f} endpoint, "
        f"{injection_results['tep_c0_injected']['0.0']['fraction_tep_c0_preferred_delta_chi2_gt_2']:.3f} C0",
        "INFO",
    )
    print_status(
        f"  [INFO] Lab-convention (phi0=0.013) TEP recovery rate (Δχ²>2): "
        f"{injection_results['endpoint_injected']['0.013']['fraction_tep_preferred_delta_chi2_gt_2']:.3f} endpoint, "
        f"{injection_results['tep_c0_injected']['0.013']['fraction_tep_c0_preferred_delta_chi2_gt_2']:.3f} C0",
        "INFO",
    )

    result = {
        "step": "08",
        "title": "Synthetic Injection Test",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methodology": {
            "description": (
                "Inject TEP-like conformal scaling into mock GW catalogs using the real "
                "event redshift/uncertainty structure, then fit LCDM, endpoint lab-fixed "
                "TEP, and TEP-C0 lab-fixed."
            ),
            "injected_phi0_values": phi0_injections,
            "injection_families": ["endpoint", "tep_c0"],
            "n_mock_per_amplitude": n_inject,
            "true_h0": H0_true,
            "noise_model": (
                "Split-normal: lower tail from GWOSC d_L_lower, upper tail from d_L_upper. "
                "Preserves the real asymmetric posterior shape."
            ),
            "fit_method": "Grid-minimized chi2 with asymmetric split-normal uncertainties",
            "detection_threshold": "Δχ² > 2 (approx 90% confidence)",
        },
        "injection_results": injection_results,
        "interpretation": (
            "At the current sample size, the test estimates sensitivity to a TEP signal "
            "and calibrates the false-positive rate under the null. As the sample grows, "
            "the recovery rate for the locked lab-scale convention should approach unity."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 08] Complete. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_08_synthetic_injections", log_dir / "step_08_synthetic_injections.log")
    set_step_logger(logger)
    main()
