#!/usr/bin/env python3
"""
TEP-LVK Step 07b — TEP Matched-Filter Statistic

Primary discovery statistic for TEP bi-metric propagation.

For each event with an independent redshift, compute the Hubble-diagram
residual in log-distance space and project it onto the locked TEP template
ln A(z). Under the null (LCDM) the residuals are noise around a constant
offset. Under TEP they carry the redshift-dependent mode ln A(z).

Observable:
    r_i = ln(d_{L,i}^{obs}) - ln(d_L^{LCDM}(z_i; H_0^{LCDM}))

Template:
    t_i = ln A(z_i) = beta * phi_0 * ((1+z_i)^n - 1)

Fit:
    r_i = alpha + gamma * t_i + epsilon_i

Predictions:
    gamma = 1   : locked corpus-sign TEP (phi_0 > 0, A(z) < 1)
    gamma = 0   : LCDM
    gamma = -1  : sign-excluded control (opposite-sign TEP)

We report:
    - gamma_hat and sigma_gamma (from weighted least squares)
    - Z_gamma = gamma_hat / sigma_gamma
    - chi2 for gamma=0, gamma=1, and free gamma
    - likelihood ratios: ln BF(TEP vs LCDM) and ln BF(TEP vs sign-excluded)
    - nonparametric coherence tests (Spearman, Kendall tau, weighted sign)
    - redshift-shuffle null control

Output:
  results/outputs/step_07b_tep_matched_filter.json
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
from core import constants as tep_const
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_07b_tep_matched_filter.json"

STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


_DL_CACHE = {}

def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    """Fast luminosity distance using vectorised trapezoidal integration."""
    cache_key = (H0, OmegaM, OmegaL)
    if cache_key not in _DL_CACHE:
        from core.cosmology import CosmologyFLRW
        _DL_CACHE[cache_key] = CosmologyFLRW(H0=H0, Om0=OmegaM, Ode0=OmegaL)
    cosmo = _DL_CACHE[cache_key]
    return cosmo.luminosity_distance(z)


def main():
    print_status("[STEP 07b] Computing TEP matched-filter statistic...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found. Run step 04 first.", "ERROR")
        sys.exit(1)

    # Use ALL events with redshift and dL for the secondary (full-sample) analysis
    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and e.get("redshift") is not None
        and e.get("d_L_GR_Mpc") > 0
        and e.get("redshift") >= 0
    ]

    # PRIMARY: independent-quality events only
    events_indep = [e for e in events_all if e.get("quality") == "independent"]
    # Fallback-only control
    events_fallback = [e for e in events_all if e.get("quality") == "fallback"]

    if not events_indep:
        print_status("  [FAIL] No independent-quality events found.", "ERROR")
        sys.exit(1)

    PHI_0 = 0.013
    N_LAB = 1.0
    BETA_LAB = tep_const.BETA_A

    def compute_matched_filter(events, label):
        if len(events) < 3:
            return {"status": "underpowered", "n_events": len(events)}

        # Grid-fit LCDM H0 on this sample
        H0_grid = np.linspace(40.0, 120.0, 401)

        def _chi2_lcdm(H0):
            chi2 = 0.0
            for evt in events:
                dl_obs = evt["d_L_GR_Mpc"]
                sigma_dl = evt.get("sigma_dl", evt.get("d_L_frac_uncertainty", 0.15) * dl_obs)
                z = evt["redshift"]
                dl_model = dL_LCDM(z, H0)
                chi2 += ((dl_obs - dl_model) / sigma_dl) ** 2
            return chi2

        chi2_lcdm_vals = np.array([_chi2_lcdm(H0) for H0 in H0_grid])
        H0_lcdm = float(H0_grid[np.argmin(chi2_lcdm_vals)])

        # Collect per-event quantities
        z_list = []
        r_list = []
        sigma_r_list = []
        t_list = []
        event_names = []

        for evt in events:
            dl_obs = evt["d_L_GR_Mpc"]
            sigma_dl = evt.get("sigma_dl", evt.get("d_L_frac_uncertainty", 0.15) * dl_obs)
            z = evt["redshift"]
            dl_lcdm = dL_LCDM(z, H0_lcdm)

            if dl_obs <= 0 or dl_lcdm <= 0:
                continue

            r = math.log(dl_obs) - math.log(dl_lcdm)
            sigma_r = sigma_dl / dl_obs  # delta ln(dL) ≈ sigma_dl / dl_obs

            t = float(math.log(tep_cosmo.phenomenological_redshift_factor(z, PHI_0, N_LAB, BETA_LAB)))

            z_list.append(z)
            r_list.append(r)
            sigma_r_list.append(sigma_r)
            t_list.append(t)
            event_names.append(evt.get("event_name", "unknown"))

        n = len(r_list)
        if n < 3:
            return {"status": "underpowered_after_filter", "n_events": n}

        z_arr = np.array(z_list, dtype=float)
        r_arr = np.array(r_list, dtype=float)
        sigma_r_arr = np.array(sigma_r_list, dtype=float)
        t_arr = np.array(t_list, dtype=float)

        # Weighted least squares: r = alpha + gamma * t
        W = 1.0 / sigma_r_arr ** 2
        sum_w = np.sum(W)
        sum_wt = np.sum(W * t_arr)
        sum_wr = np.sum(W * r_arr)
        sum_wtt = np.sum(W * t_arr ** 2)
        sum_wtr = np.sum(W * t_arr * r_arr)

        det = sum_w * sum_wtt - sum_wt ** 2
        if abs(det) < 1e-20:
            return {"status": "degenerate", "n_events": n}

        alpha_hat = (sum_wtt * sum_wr - sum_wt * sum_wtr) / det
        gamma_hat = (sum_w * sum_wtr - sum_wt * sum_wr) / det

        # Covariance matrix of [alpha, gamma]
        cov_alpha_alpha = sum_wtt / det
        cov_gamma_gamma = sum_w / det
        cov_alpha_gamma = -sum_wt / det

        sigma_gamma = math.sqrt(cov_gamma_gamma)
        sigma_alpha = math.sqrt(cov_alpha_alpha)

        Z_gamma = gamma_hat / sigma_gamma if sigma_gamma > 0 else 0.0

        # ---- Chi2 for specific gamma hypotheses (profile over alpha) ----
        def chi2_for_gamma(gamma_fixed):
            # alpha_hat(gamma) = weighted_mean(r - gamma*t)
            alpha_g = np.sum(W * (r_arr - gamma_fixed * t_arr)) / sum_w
            resid = r_arr - alpha_g - gamma_fixed * t_arr
            return float(np.sum(W * resid ** 2))

        chi2_gamma_0 = chi2_for_gamma(0.0)
        chi2_gamma_1 = chi2_for_gamma(1.0)
        chi2_gamma_neg1 = chi2_for_gamma(-1.0)
        chi2_gamma_free = np.sum(W * (r_arr - alpha_hat - gamma_hat * t_arr) ** 2)

        # Likelihood ratios (same dof for gamma=0 vs gamma=1, both have alpha free)
        ln_bf_tep_vs_lcdm = -0.5 * (chi2_gamma_1 - chi2_gamma_0)
        ln_bf_tep_vs_wrong = -0.5 * (chi2_gamma_1 - chi2_gamma_neg1)
        ln_bf_free_vs_lcdm = -0.5 * (chi2_gamma_free - chi2_gamma_0)  # free has 1 extra dof

        # ---- Nonparametric coherence tests ----
        # Spearman correlation between residual and template
        from scipy.stats import spearmanr, kendalltau
        sp_corr, sp_p = spearmanr(r_arr, t_arr)
        kt_corr, kt_p = kendalltau(r_arr, t_arr)

        # Weighted sign test: s_i = sign(residual_i * t_i)
        # Under corpus-sign TEP, high-z events (large |t|, t < 0) should have
        # negative residuals because A(z) < 1 => predicted GW distance < LCDM distance
        resid_free = r_arr - alpha_hat - gamma_hat * t_arr
        # For the sign test, use raw residual (not de-trended) because alpha absorbs the H0 offset
        raw_aligned = (r_arr - alpha_hat) * t_arr
        weighted_positive = float(np.sum(W[raw_aligned > 0])) / float(np.sum(W))

        # ---- Redshift-shuffle null control ----
        rng = np.random.default_rng(42)
        n_shuffle = 1000
        gamma_shuffles = []
        for _ in range(n_shuffle):
            t_shuffled = rng.permutation(t_arr)
            sum_wt_s = np.sum(W * t_shuffled)
            sum_wtt_s = np.sum(W * t_shuffled ** 2)
            sum_wtr_s = np.sum(W * t_shuffled * r_arr)
            det_s = sum_w * sum_wtt_s - sum_wt_s ** 2
            if abs(det_s) > 1e-20:
                gamma_s = (sum_w * sum_wtr_s - sum_wt_s * sum_wr) / det_s
                gamma_shuffles.append(float(gamma_s))

        gamma_shuffles = np.array(gamma_shuffles)
        p_shuffle = float(np.mean(np.abs(gamma_shuffles) >= abs(gamma_hat)))

        # ---- Sign-excluded control fit (flip beta) ----
        def t_wrong(z_val):
            return float(math.log(tep_cosmo.phenomenological_redshift_factor(z_val, PHI_0, N_LAB, -BETA_LAB)))

        t_wrong_arr = np.array([t_wrong(z) for z in z_list], dtype=float)
        sum_wt_w = np.sum(W * t_wrong_arr)
        sum_wtt_w = np.sum(W * t_wrong_arr ** 2)
        sum_wtr_w = np.sum(W * t_wrong_arr * r_arr)
        det_w = sum_w * sum_wtt_w - sum_wt_w ** 2
        gamma_wrong = (sum_w * sum_wtr_w - sum_wt_w * sum_wr) / det_w if abs(det_w) > 1e-20 else 0.0
        chi2_wrong_fit = chi2_for_gamma(gamma_wrong)

        print_status(f"  [INFO] --- {label} ({n} events) ---", "INFO")
        print_status(f"  [INFO] H0_LCDM = {H0_lcdm:.2f}", "INFO")
        print_status(f"  [INFO] gamma_hat = {gamma_hat:+.4f} +/- {sigma_gamma:.4f}", "INFO")
        print_status(f"  [INFO] Z_gamma   = {Z_gamma:+.3f}", "INFO")
        print_status(f"  [INFO] chi2(gamma=0) = {chi2_gamma_0:.3f}", "INFO")
        print_status(f"  [INFO] chi2(gamma=1) = {chi2_gamma_1:.3f}", "INFO")
        print_status(f"  [INFO] ln BF(TEP vs LCDM) = {ln_bf_tep_vs_lcdm:+.3f}", "INFO")
        print_status(f"  [INFO] ln BF(TEP vs sign-excluded) = {ln_bf_tep_vs_wrong:+.3f}", "INFO")
        print_status(f"  [INFO] Spearman r={sp_corr:.3f}, p={sp_p:.4f}", "INFO")
        print_status(f"  [INFO] Shuffle p={p_shuffle:.4f}", "INFO")

        return {
            "status": "ok",
            "n_events": n,
            "H0_lcdm": H0_lcdm,
            "alpha_hat": float(alpha_hat),
            "sigma_alpha": float(sigma_alpha),
            "gamma_hat": float(gamma_hat),
            "sigma_gamma": float(sigma_gamma),
            "Z_gamma": float(Z_gamma),
            "chi2_gamma_0": float(chi2_gamma_0),
            "chi2_gamma_1": float(chi2_gamma_1),
            "chi2_gamma_neg1": float(chi2_gamma_neg1),
            "chi2_gamma_free": float(chi2_gamma_free),
            "chi2_wrong_fit": float(chi2_wrong_fit),
            "ln_bf_tep_vs_lcdm": float(ln_bf_tep_vs_lcdm),
            "ln_bf_tep_vs_wrong": float(ln_bf_tep_vs_wrong),
            "ln_bf_free_vs_lcdm": float(ln_bf_free_vs_lcdm),
            "spearman_r": float(sp_corr),
            "spearman_p": float(sp_p),
            "kendall_tau": float(kt_corr),
            "kendall_p": float(kt_p),
            "weighted_positive_fraction": float(weighted_positive),
            "shuffle_p_value": float(p_shuffle),
            "gamma_shuffled_median": float(np.median(gamma_shuffles)),
            "gamma_shuffled_std": float(np.std(gamma_shuffles)),
            "event_names": event_names,
            "z_arr": z_list,
            "r_arr": [float(x) for x in r_arr],
            "t_arr": [float(x) for x in t_arr],
        }

    primary = compute_matched_filter(events_indep, "PRIMARY (independent-only)")
    secondary = compute_matched_filter(events_all, "SECONDARY (full sample)")
    fallback_control = compute_matched_filter(events_fallback, "FALLBACK-ONLY control")

    # Evidence tier classification
    def evidence_tier(gamma_hat, sigma_gamma, Z_gamma, ln_bf, shuffle_p):
        if gamma_hat is None or sigma_gamma is None:
            return "insufficient_data"
        if gamma_hat > 0 and Z_gamma > 2.0 and ln_bf > math.log(10) and shuffle_p < 0.05:
            return "strong_evidence"
        if gamma_hat > 0 and Z_gamma > 2.0 and ln_bf > 0 and shuffle_p < 0.05:
            return "evidence"
        if gamma_hat > 0 and Z_gamma > 1.0:
            return "directional_hint"
        return "inconclusive"

    primary_tier = evidence_tier(
        primary.get("gamma_hat"),
        primary.get("sigma_gamma"),
        primary.get("Z_gamma"),
        primary.get("ln_bf_tep_vs_lcdm", -999),
        primary.get("shuffle_p_value", 1.0),
    )

    result = {
        "step": "07b",
        "title": "TEP Matched-Filter Statistic",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "locked_parameters": {"phi_0": PHI_0, "n": N_LAB, "beta": BETA_LAB},
        "primary_analysis": primary,
        "secondary_analysis": secondary,
        "fallback_control": fallback_control,
        "evidence_tier": primary_tier,
        "interpretation": {
            "gamma_equals_1": "Locked TEP predicts gamma = 1 (residuals follow ln A(z) template)",
            "gamma_equals_0": "LCDM predicts gamma = 0 (no redshift-dependent residual structure)",
            "gamma_equals_neg1": "Sign-excluded control predicts gamma = -1 (opposite residual structure)",
            "evidence_tiers": {
                "directional_hint": "gamma > 0 at >1 sigma",
                "evidence": "gamma > 0 at >2 sigma, positive BF, survives shuffle",
                "strong_evidence": "gamma > 0 at >2 sigma, BF > 10, survives shuffle",
            },
        },
        "note": (
            "This is the primary discovery statistic. It tests whether GW Hubble-diagram residuals "
            "carry the redshift-dependent mode ln A(z) predicted by locked TEP bi-metric propagation. "
            "Global H0 shifts are absorbed into the nuisance parameter alpha."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 07b] Complete. Evidence tier: {primary_tier}. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_07b_tep_matched_filter", log_dir / "step_07b_tep_matched_filter.log")
    set_step_logger(logger)
    main()
