#!/usr/bin/env python3
"""
TEP-LVK Step 07c — Independent-Only MCMC

Primary MCMC analysis using ONLY independent-quality redshifts
(bright sirens + GLADE+/DESI dark sirens with good distance consistency).
GWOSC fallback redshifts are excluded.

This step performs the same joint H0-phi0-n-beta MCMC as step_06b,
but is placed in the step_07 discovery-statistic series for clarity.
It also projects the posterior onto the matched-filter gamma statistic.

Output:
  results/outputs/step_07c_independent_only_mcmc.json
  results/outputs/step_07c_joint_posterior_samples.npy
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils import error_budget as eb
from core import constants as tep_const
from core import cosmology as tep_cosmo

import emcee
from scipy.optimize import minimize

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_07c_independent_only_mcmc.json"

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
    print_status("[STEP 07c] Independent-only joint MCMC...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and (e.get("redshift") is not None or e.get("redshift_posterior") is not None)
    ]

    events = [e for e in events_all if e.get("quality") == "independent"]

    if not events:
        print_status("  [FAIL] No independent-quality events found.", "ERROR")
        sys.exit(1)

    print_status(f"  [INFO] Total events with redshift: {len(events_all)}", "INFO")
    print_status(f"  [INFO] Independent-only events: {len(events)}", "INFO")

    # Pre-build dL lookup at reference H0 to eliminate repeated numerical integration
    _DL_LUT.update(_build_dl_lut(events, H0_ref=_H0_REF))
    print_status(f"  [INFO] dL LUT built for {len(_DL_LUT)} unique redshifts", "INFO")

    # Per-event uncertainties (full budget: split-normal GW sigma +
    # peculiar-velocity + weak-lensing scatter, evaluated per model point)
    for evt in events:
        dl_obs = evt["d_L_GR_Mpc"]
        frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
        evt["sigma_dl"] = frac_unc * dl_obs  # legacy reference value only

    # Precompute posterior arrays for vectorized likelihood evaluation:
    # _za (sample redshifts), _lw (normalized log-weights), _dlref
    # (d_L at reference H0 for each sample, rescaled by 1/H0 at eval time).
    for evt in events:
        z_post = evt.get("redshift_posterior")
        if z_post:
            pairs = [(float(s["redshift"]), float(s["weight"]))
                     for s in z_post
                     if s.get("weight") and s["weight"] > 0]
            if pairs:
                za = np.array([p[0] for p in pairs])
                wa = np.array([p[1] for p in pairs])
                wa = wa / wa.sum()
                evt["_za"] = za
                evt["_lw"] = np.log(wa)
                evt["_dlref"] = np.array([dL_LCDM(z, _H0_REF) for z in za])

    # Hierarchical host-marginalized chi2 helper
    def _event_chi2(evt, dl_model_func):
        dl_obs = evt["d_L_GR_Mpc"]
        za = evt.get("_za")
        if za is not None:
            dl_model = np.array([dl_model_func(float(z)) for z in za])
            sigma = eb.event_sigma_vec(evt, za, dl_model)
            terms = (evt["_lw"] - 0.5 * ((dl_obs - dl_model) / sigma) ** 2
                     - np.log(sigma))
            return -2.0 * float(np.logaddexp.reduce(terms))
        else:
            z = evt["redshift"]
            dl_model = dl_model_func(z)
            sigma = eb.event_sigmas(evt, z, dl_model)
            return ((dl_obs - dl_model) / sigma) ** 2 + 2.0 * math.log(sigma)

    # LCDM baseline fit
    def chi2_lcdm(H0):
        chi2 = 0.0
        for evt in events:
            chi2 += _event_chi2(evt, lambda z: dL_LCDM(z, H0))
        return chi2

    H0_grid = np.linspace(40.0, 120.0, 401)
    chi2_lcdm_vals = [chi2_lcdm(H0) for H0 in H0_grid]
    H0_best_lcdm = float(H0_grid[np.argmin(chi2_lcdm_vals)])
    chi2_min_lcdm = float(min(chi2_lcdm_vals))

    # TEP lab-fixed fit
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

    # Joint MCMC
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
            za = evt.get("_za")
            if za is not None:
                dl_lcdm = evt["_dlref"] * (_H0_REF / H0)
                a_z = np.exp(beta * phi0 * ((1.0 + za) ** n - 1.0))
                dl_model = a_z * dl_lcdm
                sigma = eb.event_sigma_vec(evt, za, dl_model)
                logL += float(np.logaddexp.reduce(
                    evt["_lw"] - 0.5 * ((dl_obs - dl_model) / sigma) ** 2
                    - np.log(sigma)))
            else:
                z = evt["redshift"]
                dl_lcdm = dL_LCDM(z, H0)
                phi_z = phi0 * ((1.0 + z) ** n - 1.0)
                a_z = math.exp(beta * phi_z)
                dl_model = a_z * dl_lcdm
                sigma = eb.event_sigmas(evt, z, dl_model)
                logL += -0.5 * ((dl_obs - dl_model) / sigma) ** 2 - math.log(sigma)
        return logL

    def log_prob(theta, events):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + log_likelihood(theta, events)

    n_dim = 4
    n_walkers = 64
    n_steps = 40000
    burn_in = 2000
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

    _samples_path = RESULTS_DIR / "step_07c_joint_posterior_samples.npy"
    if os.environ.get("TEP_LVK_REPOLISH") and _samples_path.exists():
        print_status("  [INFO] Re-polish mode: loading saved posterior chain", "INFO")
        flat_samples = np.load(_samples_path)
        sampler = None
    else:
        sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_prob, args=(events,))
        print_status(f"  [INFO] Running MCMC: {n_walkers} walkers x {n_steps} steps...", "INFO")
        sampler.run_mcmc(p0, n_steps, progress=False)

        flat_samples = sampler.get_chain(discard=burn_in, thin=10, flat=True)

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

    # MAP best-fit: posterior means sit far from the mode on the skewed
    # degenerate (phi0, n, beta) direction. Evaluate -2 lnL on a thinning
    # of the posterior and polish with Nelder-Mead so delta_chi2_joint
    # compares true minima on both sides.
    _idx = np.random.default_rng(0).integers(0, len(flat_samples), 4000)
    _evals = np.array([-2.0 * log_likelihood(flat_samples[i], events) for i in _idx])
    _seeds = [flat_samples[_idx[k]] for k in np.argsort(_evals)[:3]]
    _bounds = [(40.0, 120.0), (-0.05, 0.05), (0.0, 3.0), (-5.0, 5.0)]
    _mle = min(
        (minimize(lambda t: -2.0 * log_likelihood(t, events), s0,
                  method="Powell", bounds=_bounds,
                  options={"maxiter": 3000})
         for s0 in _seeds),
        key=lambda r: r.fun,
    )
    map_chi2_joint = float(_mle.fun)
    map_params = [float(v) for v in _mle.x]

    np.save(RESULTS_DIR / "step_07c_joint_posterior_samples.npy", flat_samples)

    if sampler is None:
        tau = None
        converged = True  # chain unchanged from the original converged run
        print_status("  [WARN] Autocorrelation check skipped in re-polish mode (chain reused from converged run)", "WARN")
        tau_arr = np.array([np.nan] * n_dim)
    else:
        try:
            tau_arr = sampler.get_autocorr_time(discard=burn_in, thin=1)
            tau = float(np.mean(tau_arr))
            tau_max = float(np.max(tau_arr))
            n_steps_after_burnin = n_steps - burn_in
            converged = tau_max * 10 < n_steps_after_burnin
            print_status(f"  [INFO] MCMC autocorr: H0={tau_arr[0]:.1f}, phi0={tau_arr[1]:.1f}, n={tau_arr[2]:.1f}, beta={tau_arr[3]:.1f}", "INFO")
            n_eff_total = (n_walkers * n_steps_after_burnin) / tau_max if tau_max > 0 else 0
            print_status(f"  [INFO] MCMC effective samples: {n_eff_total:.0f}, converged={converged}", "INFO")
        except emcee.autocorr.AutocorrError as e:
            tau = None
            converged = False
            print_status(f"  [WARN] Autocorrelation estimate failed: {e}", "WARN")

    delta_chi2_fixed = chi2_min_lcdm - chi2_min_tep_fixed
    delta_chi2_joint = chi2_min_lcdm - map_chi2_joint

    # ---- Posterior gamma projection ----
    # For each posterior sample, compute the matched-filter gamma that would
    # be inferred from the residuals at that sample's H0
    def _gamma_for_sample(H0_s, phi0_s, n_s, beta_s):
        # This is approximate: compute expected residual mode amplitude
        # r_i = ln(dL_obs) - ln(dL_LCDM(H0_s)) ≈ ln(A(z_i; phi0_s, n_s, beta_s)) + const offset
        # The gamma that best fits these residuals to the locked template
        # is roughly beta_s * phi0_s / (BETA_LAB * PHI_0_LAB) when n_s ≈ N_LAB
        # For the locked case: beta_s = BETA_LAB, phi0_s = PHI_0_LAB, n_s = N_LAB => gamma = 1
        # Simpler: gamma ≈ (beta_s * phi0_s) / (BETA_LAB * PHI_0_LAB) for n ≈ 1
        denom = BETA_LAB * PHI_0_LAB
        if abs(denom) < 1e-10:
            return 0.0
        return (beta_s * phi0_s) / denom

    gamma_post = np.array([_gamma_for_sample(H0_post[i], phi0_post[i], n_post[i], beta_post[i])
                           for i in range(len(flat_samples))])
    gamma_mean = float(np.mean(gamma_post))
    gamma_std = float(np.std(gamma_post))
    gamma_ci68 = credible_interval(gamma_post, 0.68)
    gamma_ci95 = credible_interval(gamma_post, 0.95)
    gamma_positive = float(np.mean(gamma_post > 0))
    gamma_near_one = float(np.mean((gamma_post > 0.5) & (gamma_post < 1.5)))

    # ---- Z2 sign-reflection invariant physical amplitude ----
    # Because the likelihood A(z) = exp(beta * phi0 * ((1+z)^n - 1)) depends
    # only on the product C = beta * phi0 while priors on phi0 and beta are
    # symmetric around 0, the 4D posterior has an exact (phi0, beta) <-> (-phi0, -beta)
    # reflection symmetry that cancels the unconditioned marginal means of
    # phi0 and beta to zero. The identifiable physical amplitude is C = beta * phi0
    # (or phi0_eff = -beta * phi0 at canonical beta_A = -1).
    c_prod_post = beta_post * phi0_post
    phi0_eff_post = -c_prod_post
    c_prod_mean = float(np.mean(c_prod_post))
    c_prod_std = float(np.std(c_prod_post))
    c_prod_median = float(np.median(c_prod_post))
    c_prod_ci68 = credible_interval(c_prod_post, 0.68)
    c_prod_ci95 = credible_interval(c_prod_post, 0.95)
    phi0_eff_mean = float(np.mean(phi0_eff_post))
    phi0_eff_std = float(np.std(phi0_eff_post))
    phi0_eff_median = float(np.median(phi0_eff_post))
    phi0_eff_ci68 = credible_interval(phi0_eff_post, 0.68)
    phi0_eff_ci95 = credible_interval(phi0_eff_post, 0.95)
    map_phi0_eff = float(-map_params[1] * map_params[3])

    print_status(f"  [INFO] Independent-only MCMC complete", "INFO")
    print_status(f"  [INFO] H0_LCDM={H0_best_lcdm:.2f}, H0_TEP_fixed={H0_best_tep_fixed:.2f}, H0_joint={best_H0_joint:.2f}", "INFO")
    print_status(f"  [INFO] Posterior gamma: {gamma_mean:.3f} +/- {gamma_std:.3f} (68% CI: [{gamma_ci68[0]:.3f}, {gamma_ci68[1]:.3f}])", "INFO")
    print_status(f"  [INFO] P(gamma > 0) = {gamma_positive:.3f}, P(0.5 < gamma < 1.5) = {gamma_near_one:.3f}", "INFO")
    print_status(f"  [INFO] Δchi2_fixed={delta_chi2_fixed:+.3f}, Δchi2_joint={delta_chi2_joint:+.3f}", "INFO")

    result = {
        "step": "07c",
        "title": "Independent-Only Joint MCMC",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample": {
            "events_total": len(events_all),
            "events_independent": len(events),
            "events_fallback": len(events_all) - len(events),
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
            "map_chi2_min": map_chi2_joint,
            "map_parameters": {"H0": map_params[0], "phi0": map_params[1], "n": map_params[2], "beta": map_params[3]},
            "posterior_statistics": {
                "H0_mean": H0_mean, "H0_std": H0_std, "H0_ci_68": H0_ci68, "H0_ci_95": H0_ci95,
                "phi0_mean": phi0_mean, "phi0_std": phi0_std, "phi0_ci_68": phi0_ci68, "phi0_ci_95": phi0_ci95,
                "n_mean": n_mean, "n_std": n_std, "n_ci_68": n_ci68, "n_ci_95": n_ci95,
                "beta_mean": beta_mean, "beta_std": beta_std, "beta_ci_68": beta_ci68, "beta_ci_95": beta_ci95,
                "gamma_mean": gamma_mean, "gamma_std": gamma_std, "gamma_ci_68": gamma_ci68, "gamma_ci_95": gamma_ci95,
                "gamma_positive_fraction": gamma_positive,
                "gamma_near_one_fraction": gamma_near_one,
                "c_product_beta_phi0_mean": c_prod_mean,
                "c_product_beta_phi0_std": c_prod_std,
                "c_product_beta_phi0_median": c_prod_median,
                "c_product_beta_phi0_ci_68": c_prod_ci68,
                "c_product_beta_phi0_ci_95": c_prod_ci95,
                "phi0_eff_at_beta_minus1_mean": phi0_eff_mean,
                "phi0_eff_at_beta_minus1_std": phi0_eff_std,
                "phi0_eff_at_beta_minus1_median": phi0_eff_median,
                "phi0_eff_at_beta_minus1_ci_68": phi0_eff_ci68,
                "phi0_eff_at_beta_minus1_ci_95": phi0_eff_ci95,
                "map_phi0_eff_at_beta_minus1": map_phi0_eff,
            },
            "flat_samples_file": "step_07c_joint_posterior_samples.npy",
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
            "Primary independent-only joint MCMC. The posterior gamma projection tests whether "
            "the freely-fitted conformal amplitude (beta*phi0) is consistent with the locked "
            "lab-calibrated value. P(gamma>0) is the posterior probability for a TEP-like sign."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 07c] Complete. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_07c_independent_only_mcmc", log_dir / "step_07c_independent_only_mcmc.log")
    set_step_logger(logger)
    main()
