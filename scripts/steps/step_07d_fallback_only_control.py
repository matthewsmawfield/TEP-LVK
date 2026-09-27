#!/usr/bin/env python3
"""
TEP-LVK Step 07d — Fallback-Only Control MCMC

Control analysis using ONLY GWOSC fallback redshifts.
These redshifts are derived from LVK distance posteriors under a fiducial
Planck LCDM cosmology, so they are circular for cosmological tests. If TEP
is a real physical effect, the fallback-only sample should show a WEAKER or
ABSENT signal compared with the independent-only sample, because circular
redshifts anchor the data to LCDM and suppress any genuine metric-sector
divergence.

Output:
  results/outputs/step_07d_fallback_only_control.json
  results/outputs/step_07d_joint_posterior_samples.npy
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

import emcee

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_07d_fallback_only_control.json"

STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


_DL_LUT = {}
_H0_REF = 70.0

def _build_dl_lut(events, H0_ref=70.0, OmegaM=0.315):
    """Pre-compute dL at reference H0 for all unique redshifts (including posterior samples)."""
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
    """dL via pre-computed lookup + 1/H0 scaling (flat LCDM)."""
    z = float(z)
    if z not in _DL_LUT:
        from core.cosmology import luminosity_distance_lcdm
        _DL_LUT[z] = float(luminosity_distance_lcdm(z, _H0_REF, OmegaM))
    return _DL_LUT[z] * (_H0_REF / H0)


def main():
    print_status("[STEP 07d] Fallback-only control MCMC...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and (e.get("redshift") is not None or e.get("redshift_posterior") is not None)
    ]

    events = [e for e in events_all if e.get("quality") == "fallback"]

    if not events:
        print_status("  [WARN] No fallback-quality events found; control analysis skipped.", "WARN")
        result = {
            "step": "07d",
            "title": "Fallback-Only Control MCMC",
            "status": "SKIPPED",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reason": "No fallback-quality events in step 04 output.",
        }
        with open(OUTPUT, "w") as f:
            json.dump(result, f, indent=2)
        print_status(f"\n[STEP 07d] Skipped. Output written to {OUTPUT}", "SUCCESS")
        return

    print_status(f"  [INFO] Total events: {len(events_all)}", "INFO")
    print_status(f"  [INFO] Fallback-only events (control): {len(events)}", "INFO")

    # Pre-build dL lookup at reference H0 to eliminate repeated numerical integration
    _DL_LUT.update(_build_dl_lut(events, H0_ref=_H0_REF))
    print_status(f"  [INFO] dL LUT built for {len(_DL_LUT)} unique redshifts", "INFO")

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

    def chi2_lcdm(H0):
        chi2 = 0.0
        for evt in events:
            chi2 += _event_chi2(evt, lambda z: dL_LCDM(z, H0))
        return chi2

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

    def log_prior(theta):
        H0, phi0, n, beta = theta
        if (40.0 < H0 < 120.0 and -0.05 < phi0 < 0.05 and
                0.0 <= n <= 3.0 and -5.0 < beta < 5.0):
            return 0.0
        return -np.inf

    def log_likelihood(theta, events):
        H0, phi0, n, beta = theta
        logL = 0.0
        for evt in events:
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
                    dl_lcdm = dL_LCDM(z, H0)
                    phi_z = phi0 * ((1.0 + z) ** n - 1.0)
                    a_z = math.exp(beta * phi_z)
                    dl_model = a_z * dl_lcdm
                    chi2_term = -0.5 * ((dl_obs - dl_model) / sigma) ** 2
                    log_terms.append(np.log(w) + chi2_term)
                if not log_terms:
                    return -np.inf
                logL += float(np.logaddexp.reduce(log_terms))
            else:
                z = evt["redshift"]
                dl_lcdm = dL_LCDM(z, H0)
                phi_z = phi0 * ((1.0 + z) ** n - 1.0)
                a_z = math.exp(beta * phi_z)
                dl_model = a_z * dl_lcdm
                logL += -0.5 * ((dl_obs - dl_model) / sigma) ** 2
        return logL

    def log_prob(theta, events):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + log_likelihood(theta, events)

    n_dim = 4
    n_walkers = 64
    n_steps = 3000
    rng = np.random.default_rng(42)
    p0 = np.zeros((n_walkers, n_dim))
    p0[:, 0] = H0_best_lcdm + rng.normal(0, 1.0, size=n_walkers)
    p0[:, 1] = 0.013 + rng.normal(0, 0.003, size=n_walkers)
    p0[:, 2] = 1.0 + rng.normal(0, 0.3, size=n_walkers)
    p0[:, 3] = rng.normal(0, 1.5, size=n_walkers)
    p0[:, 0] = np.clip(p0[:, 0], 40.1, 119.9)
    p0[:, 1] = np.clip(p0[:, 1], -0.049, 0.049)
    p0[:, 2] = np.clip(p0[:, 2], 0.01, 2.99)
    p0[:, 3] = np.clip(p0[:, 3], -4.9, 4.9)

    sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_prob, args=(events,))
    print_status(f"  [INFO] Running MCMC: {n_walkers} walkers x {n_steps} steps...", "INFO")
    sampler.run_mcmc(p0, n_steps, progress=False)

    flat_samples = sampler.get_chain(discard=1000, thin=10, flat=True)

    H0_post = flat_samples[:, 0]
    phi0_post = flat_samples[:, 1]
    n_post = flat_samples[:, 2]
    beta_post = flat_samples[:, 3]

    def credible_interval(samples, level=0.68):
        lower = np.percentile(samples, (1 - level) / 2 * 100)
        upper = np.percentile(samples, (1 + level) / 2 * 100)
        return float(lower), float(upper)

    H0_mean = float(np.mean(H0_post))
    H0_std = float(np.std(H0_post))
    phi0_mean = float(np.mean(phi0_post))
    phi0_std = float(np.std(phi0_post))
    n_mean = float(np.mean(n_post))
    n_std = float(np.std(n_post))
    beta_mean = float(np.mean(beta_post))
    beta_std = float(np.std(beta_post))

    H0_ci68 = credible_interval(H0_post, 0.68)
    H0_ci95 = credible_interval(H0_post, 0.95)
    phi0_ci68 = credible_interval(phi0_post, 0.68)
    phi0_ci95 = credible_interval(phi0_post, 0.95)
    n_ci68 = credible_interval(n_post, 0.68)
    n_ci95 = credible_interval(n_post, 0.95)
    beta_ci68 = credible_interval(beta_post, 0.68)
    beta_ci95 = credible_interval(beta_post, 0.95)

    best_H0_joint = H0_mean
    best_phi0 = phi0_mean
    best_n = n_mean
    best_beta = beta_mean
    best_chi2_joint = -2.0 * log_likelihood([best_H0_joint, best_phi0, best_n, best_beta], events)

    np.save(RESULTS_DIR / "step_07d_joint_posterior_samples.npy", flat_samples)

    try:
        tau_arr = sampler.get_autocorr_time(discard=1000, thin=1)
        tau = float(np.mean(tau_arr))
        tau_max = float(np.max(tau_arr))
        n_steps_after_burnin = n_steps - 1000
        converged = tau_max * 10 < n_steps_after_burnin
        print_status(f"  [INFO] MCMC autocorr: H0={tau_arr[0]:.1f}, phi0={tau_arr[1]:.1f}, n={tau_arr[2]:.1f}, beta={tau_arr[3]:.1f}", "INFO")
        n_eff_total = (n_walkers * n_steps_after_burnin) / tau_max if tau_max > 0 else 0
        print_status(f"  [INFO] MCMC effective samples: {n_eff_total:.0f}, converged={converged}", "INFO")
    except emcee.autocorr.AutocorrError as e:
        tau = None
        converged = False
        print_status(f"  [WARN] Autocorrelation estimate failed: {e}", "WARN")

    delta_chi2_fixed = chi2_min_lcdm - chi2_min_tep_fixed
    delta_chi2_joint = chi2_min_lcdm - best_chi2_joint

    # Posterior gamma projection (same formula as 07c)
    denom = BETA_LAB * PHI_0_LAB
    gamma_post = (beta_post * phi0_post) / denom if abs(denom) > 1e-10 else np.zeros_like(beta_post)
    gamma_mean = float(np.mean(gamma_post))
    gamma_std = float(np.std(gamma_post))
    gamma_ci68 = credible_interval(gamma_post, 0.68)
    gamma_positive = float(np.mean(gamma_post > 0))

    print_status(f"  [INFO] Fallback-only control complete", "INFO")
    print_status(f"  [INFO] H0_LCDM={H0_best_lcdm:.2f}, H0_TEP_fixed={H0_best_tep_fixed:.2f}, H0_joint={best_H0_joint:.2f}", "INFO")
    print_status(f"  [INFO] Posterior gamma: {gamma_mean:.3f} +/- {gamma_std:.3f}", "INFO")
    print_status(f"  [INFO] P(gamma > 0) = {gamma_positive:.3f}", "INFO")
    print_status(f"  [INFO] Δchi2_fixed={delta_chi2_fixed:+.3f}, Δchi2_joint={delta_chi2_joint:+.3f}", "INFO")

    result = {
        "step": "07d",
        "title": "Fallback-Only Control MCMC",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample": {
            "events_total": len(events_all),
            "events_fallback": len(events),
            "note": "GWOSC fallback redshifts are circular (derived from d_L under fiducial LCDM).",
        },
        "lcdm_fit": {
            "best_fit_h0": H0_best_lcdm,
            "chi2_min": chi2_min_lcdm,
        },
        "tep_lab_fixed_fit": {
            "best_fit_h0": H0_best_tep_fixed,
            "chi2_min": chi2_min_tep_fixed,
            "fixed_parameters": {"phi_0": PHI_0_LAB, "n": N_LAB, "beta": BETA_LAB},
        },
        "tep_joint_fit": {
            "best_fit_h0": best_H0_joint,
            "best_fit_phi0": best_phi0,
            "best_fit_n": best_n,
            "best_fit_beta": best_beta,
            "chi2_min": best_chi2_joint,
            "posterior_statistics": {
                "H0_mean": H0_mean, "H0_std": H0_std, "H0_ci_68": H0_ci68, "H0_ci_95": H0_ci95,
                "phi0_mean": phi0_mean, "phi0_std": phi0_std, "phi0_ci_68": phi0_ci68, "phi0_ci_95": phi0_ci95,
                "n_mean": n_mean, "n_std": n_std, "n_ci_68": n_ci68, "n_ci_95": n_ci95,
                "beta_mean": beta_mean, "beta_std": beta_std, "beta_ci_68": beta_ci68, "beta_ci_95": beta_ci95,
                "gamma_mean": gamma_mean, "gamma_std": gamma_std, "gamma_ci_68": gamma_ci68,
                "gamma_positive_fraction": gamma_positive,
            },
            "flat_samples_file": "step_07d_joint_posterior_samples.npy",
        },
        "model_comparison": {
            "delta_chi2_lab_fixed": delta_chi2_fixed,
            "delta_chi2_joint": delta_chi2_joint,
        },
        "mcmc_diagnostics": {
            "autocorr_time": tau,
            "converged": converged,
            "n_samples": len(flat_samples),
        },
        "note": (
            "Fallback-only control. If TEP is physical, the independent-only sample should show "
            "a stronger signal than this fallback control, because circular redshifts suppress "
            "the metric-sector divergence by construction."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 07d] Complete. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_07d_fallback_only_control", log_dir / "step_07d_fallback_only_control.log")
    set_step_logger(logger)
    main()
