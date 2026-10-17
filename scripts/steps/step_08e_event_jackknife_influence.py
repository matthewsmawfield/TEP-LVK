#!/usr/bin/env python3
"""
TEP-LVK Step 08e — Event Jackknife Influence

Test whether the TEP signal is driven by a small number of events.
For a discovery-candidate paper, the effect must be robust against:
  - removal of any single event
  - removal of the most influential events
  - removal of GW170817
  - removal of low-z or high-z subsets
  - removal of the largest-distance-error quartile

Each variant recomputes:
  - H0_LCDM, H0_TEP_fixed
  - chi2_LCDM, chi2_TEP_fixed, delta_chi2
  - matched-filter gamma and Z_gamma

Output:
  results/outputs/step_08e_event_jackknife_influence.json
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
from core import constants as tep_const
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_08e_event_jackknife_influence.json"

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


def fit_lcdm_and_tep(events):
    """Grid-fit LCDM and TEP lab-fixed on a given event subset."""
    if len(events) < 2:
        return None

    # Per-event uncertainties (split-normal GW + peculiar velocity + lensing)
    for evt in events:
        dl_obs = evt["d_L_GR_Mpc"]
        frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
        evt["sigma_dl"] = frac_unc * dl_obs  # legacy reference value only

    def _event_chi2(evt, dl_model_func):
        dl_obs = evt["d_L_GR_Mpc"]
        z = evt["redshift"]
        dl_model = dl_model_func(z)
        sigma = eb.event_sigmas(evt, z, dl_model)
        return ((dl_obs - dl_model) / sigma) ** 2 + 2.0 * math.log(sigma)

    def chi2_lcdm(H0):
        return sum(_event_chi2(evt, lambda z: dL_LCDM(z, H0)) for evt in events)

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

    H0_grid = np.linspace(40.0, 120.0, 401)
    chi2_lcdm_vals = np.array([chi2_lcdm(H0) for H0 in H0_grid])
    chi2_tep_vals = np.array([chi2_tep_fixed(H0) for H0 in H0_grid])

    H0_best_lcdm = float(H0_grid[np.argmin(chi2_lcdm_vals)])
    H0_best_tep = float(H0_grid[np.argmin(chi2_tep_vals)])
    chi2_min_lcdm = float(np.min(chi2_lcdm_vals))
    chi2_min_tep = float(np.min(chi2_tep_vals))

    # Matched-filter gamma on this subset
    z_list = []
    r_list = []
    sigma_r_list = []
    t_list = []
    for evt in events:
        dl_obs = evt["d_L_GR_Mpc"]
        z = evt["redshift"]
        dl_lcdm = dL_LCDM(z, H0_best_lcdm)
        if dl_obs <= 0 or dl_lcdm <= 0:
            continue
        r = math.log(dl_obs) - math.log(dl_lcdm)
        sigma_dl = eb.event_sigmas(evt, z, dl_lcdm)
        sigma_r = sigma_dl / dl_obs
        t = float(math.log(tep_cosmo.phenomenological_redshift_factor(z, PHI_0_LAB, N_LAB, BETA_LAB)))
        z_list.append(z)
        r_list.append(r)
        sigma_r_list.append(sigma_r)
        t_list.append(t)

    n = len(r_list)
    gamma_hat = None
    sigma_gamma = None
    Z_gamma = None
    if n >= 3:
        z_arr = np.array(z_list, dtype=float)
        r_arr = np.array(r_list, dtype=float)
        sigma_r_arr = np.array(sigma_r_list, dtype=float)
        t_arr = np.array(t_list, dtype=float)
        W = 1.0 / sigma_r_arr ** 2
        sum_w = np.sum(W)
        sum_wt = np.sum(W * t_arr)
        sum_wr = np.sum(W * r_arr)
        sum_wtt = np.sum(W * t_arr ** 2)
        sum_wtr = np.sum(W * t_arr * r_arr)
        det = sum_w * sum_wtt - sum_wt ** 2
        if abs(det) > 1e-20:
            gamma_hat = float((sum_w * sum_wtr - sum_wt * sum_wr) / det)
            sigma_gamma = float(math.sqrt(sum_w / det))
            Z_gamma = gamma_hat / sigma_gamma if sigma_gamma > 0 else 0.0

    return {
        "n_events": len(events),
        "H0_lcdm": H0_best_lcdm,
        "H0_tep_fixed": H0_best_tep,
        "chi2_lcdm": chi2_min_lcdm,
        "chi2_tep_fixed": chi2_min_tep,
        "delta_chi2": float(chi2_min_lcdm - chi2_min_tep),
        "gamma_hat": gamma_hat,
        "sigma_gamma": sigma_gamma,
        "Z_gamma": Z_gamma,
        "mean_z": float(np.mean([e["redshift"] for e in events])) if events else None,
        "max_z": float(np.max([e["redshift"] for e in events])) if events else None,
    }


def main():
    print_status("[STEP 08e] Event jackknife influence...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_indep = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and e.get("redshift") is not None
        and e.get("quality") == "independent"
        and e.get("d_L_GR_Mpc") > 0
    ]

    if len(events_indep) < 5:
        print_status("  [FAIL] Too few independent events for jackknife.", "ERROR")
        sys.exit(1)

    # Pre-build dL lookup at reference H0 to eliminate repeated numerical integration
    _DL_LUT.update(_build_dl_lut(events_indep, H0_ref=_H0_REF))
    print_status(f"  [INFO] dL LUT built for {len(_DL_LUT)} unique redshifts", "INFO")

    # Baseline (all events)
    baseline = fit_lcdm_and_tep(events_indep)
    print_status(f"  [INFO] Baseline: {baseline['n_events']} events, gamma={baseline.get('gamma_hat')}, Z={baseline.get('Z_gamma')}", "INFO")

    variants = {}

    # 1. Leave-one-out
    loo_results = []
    for evt in events_indep:
        subset = [e for e in events_indep if e["event_name"] != evt["event_name"]]
        res = fit_lcdm_and_tep(subset)
        loo_results.append({"removed": evt["event_name"], **res})
    variants["leave_one_out"] = loo_results

    # 2. Remove top 5% most influential (by Cook's distance proxy: event chi2 contribution)
    # Approximate: compute per-event chi2 under baseline LCDM and TEP
    def per_event_chi2(evt, H0, model="lcdm"):
        dl_obs = evt["d_L_GR_Mpc"]
        sigma_dl = evt.get("d_L_frac_uncertainty", 0.15) * dl_obs
        z = evt["redshift"]
        if model == "lcdm":
            dl_model = dL_LCDM(z, H0)
        else:
            phi_z = 0.013 * ((1.0 + z) ** 1.0 - 1.0)
            a_z = math.exp(tep_const.BETA_A * phi_z)
            dl_model = a_z * dL_LCDM(z, H0)
        return ((dl_obs - dl_model) / sigma_dl) ** 2

    lcdm_chi2s = [per_event_chi2(evt, baseline["H0_lcdm"], "lcdm") for evt in events_indep]
    tep_chi2s = [per_event_chi2(evt, baseline["H0_tep_fixed"], "tep") for evt in events_indep]
    total_chi2s = [l + t for l, t in zip(lcdm_chi2s, tep_chi2s)]
    n_remove = max(1, int(round(0.05 * len(events_indep))))
    top_indices = np.argsort(total_chi2s)[-n_remove:]
    removed_names = [events_indep[i]["event_name"] for i in top_indices]
    subset_top = [e for e in events_indep if e["event_name"] not in removed_names]
    variants["remove_top_5pct_influential"] = {
        "removed_events": removed_names,
        **fit_lcdm_and_tep(subset_top),
    }

    # 3. Remove GW170817
    subset_no_170817 = [e for e in events_indep if e.get("commonName") != "GW170817" and "GW170817" not in e.get("event_name", "")]
    variants["remove_GW170817"] = fit_lcdm_and_tep(subset_no_170817)

    # 4. Remove z < 0.03
    subset_high_z = [e for e in events_indep if e["redshift"] >= 0.03]
    variants["remove_z_below_0.03"] = fit_lcdm_and_tep(subset_high_z)

    # 5. Remove z > 0.3
    subset_low_z = [e for e in events_indep if e["redshift"] <= 0.3]
    variants["remove_z_above_0.3"] = fit_lcdm_and_tep(subset_low_z)

    # 6. Remove largest-distance-error quartile
    frac_unc_list = [e.get("d_L_frac_uncertainty", 0.15) for e in events_indep]
    cutoff = np.percentile(frac_unc_list, 75)
    subset_good_precision = [e for e in events_indep if e.get("d_L_frac_uncertainty", 0.15) <= cutoff]
    variants["remove_largest_error_quartile"] = fit_lcdm_and_tep(subset_good_precision)

    # Stability assessment
    gamma_values = [v.get("gamma_hat") for v in variants.values() if isinstance(v, dict) and v.get("gamma_hat") is not None]
    if baseline.get("gamma_hat") is not None:
        gamma_values.append(baseline["gamma_hat"])

    gamma_stable = all(g > 0 for g in gamma_values) if gamma_values else False
    sign_changes = sum(1 for g in gamma_values if g is not None and g <= 0)

    print_status(f"  [INFO] Jackknife variants computed: {len(variants)}", "INFO")
    print_status(f"  [INFO] Gamma always positive: {gamma_stable}", "INFO")
    print_status(f"  [INFO] Sign changes: {sign_changes}/{len(gamma_values)}", "INFO")

    result = {
        "step": "08e",
        "title": "Event Jackknife Influence",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline": baseline,
        "variants": variants,
        "stability": {
            "gamma_always_positive": gamma_stable,
            "sign_changes": sign_changes,
            "n_tests": len(gamma_values),
            "assessment": (
                "Signal is robust" if gamma_stable and sign_changes == 0 else
                "Signal shows some sensitivity to event subset" if sign_changes <= 1 else
                "Signal is fragile — driven by subset of events"
            ),
        },
        "note": (
            "A discovery-candidate signal must survive leave-one-out removal, exclusion of the "
            "brightest/loudest event, and restriction to well-measured or intermediate-redshift subsamples."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 08e] Complete. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_08e_event_jackknife_influence", log_dir / "step_08e_event_jackknife_influence.log")
    set_step_logger(logger)
    main()
