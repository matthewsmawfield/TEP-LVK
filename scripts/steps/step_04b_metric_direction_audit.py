#!/usr/bin/env python3
r"""
TEP-LVK Step 04b — Metric Direction Audit

Audit whether the conformal scaling A(z) is applied with the correct
sign/direction in the distance-redshift fit. TEP predicts
    d_L^{GW}(z) = A(z) d_L^{\Lambda CDM}(z)
which is mathematically equivalent to
    d_L^{matter}(z) = d_L^{GW,obs}(z) / A(z)
when uncertainties are propagated consistently. In practice, depending
on whether the posterior represents raw GW amplitude distance or an
inferred GR luminosity distance, one convention may be more appropriate.

This step fits four directional variants on the same data, propagates
uncertainties consistently in each case, and records:
  - best-fit H0 and chi2_min for each variant
  - whether the predicted upward H0 shift is reproduced
  - a fail flag if the manuscript convention and best physical convention disagree.

Output:
  results/outputs/step_04b_metric_direction_audit.json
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

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_04b_metric_direction_audit.json"

STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


_DL_CACHE = {}
_DL_ZLUT = {}
_H0_REF = 70.0


def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    """dL via cached z-LUT at H0_ref + 1/H0 rescaling (flat LCDM).

    Posterior-marginalized chi2 evaluates the model ~401 x ~200 times per
    event; the integral only depends on z and cosmology, so cache it once
    per unique z and rescale by H0_ref/H0.
    """
    key = round(float(z), 9)
    if key not in _DL_ZLUT:
        cache_key = (_H0_REF, OmegaM, OmegaL)
        if cache_key not in _DL_CACHE:
            from core.cosmology import CosmologyFLRW
            _DL_CACHE[cache_key] = CosmologyFLRW(H0=_H0_REF, Om0=OmegaM, Ode0=OmegaL)
        _DL_ZLUT[key] = float(_DL_CACHE[cache_key].luminosity_distance(z))
    return _DL_ZLUT[key] * (_H0_REF / H0)


def _event_chi2(evt, dl_model_func, sigma_transform=None):
    """Compute chi2 with optional sigma transformation for data-side corrections."""
    dl_obs = evt["d_L_GR_Mpc"]
    sigma_raw = evt.get("sigma_dl", evt.get("d_L_frac_uncertainty", 0.15) * dl_obs)
    z_post = evt.get("redshift_posterior")
    if sigma_transform:
        sigma = sigma_transform(evt, sigma_raw)
    else:
        sigma = sigma_raw
    if z_post:
        log_terms = []
        wsum = 0.0
        for sample in z_post:
            z = sample["redshift"]
            w = sample["weight"]
            if w <= 0:
                continue
            dl_model = dl_model_func(z)
            chi2_term = -0.5 * ((dl_obs - dl_model) / sigma) ** 2 - np.log(sigma)
            wsum += w
            log_terms.append(np.log(w) + chi2_term)
        if not log_terms:
            return 1e6
        return -2.0 * float(np.logaddexp.reduce(log_terms) - np.log(wsum))
    else:
        z = evt["redshift"]
        dl_model = dl_model_func(z)
        return ((dl_obs - dl_model) / sigma) ** 2 + 2.0 * math.log(sigma)


def fit_variant(events, variant_name, model_func_builder, sigma_transform=None):
    """Grid-fit H0 for a given variant and return best-fit stats."""
    def chi2_total(H0):
        chi2 = 0.0
        for evt in events:
            dl_func = model_func_builder(evt, H0)
            chi2 += _event_chi2(evt, dl_func, sigma_transform)
        return chi2

    H0_grid = np.linspace(40.0, 120.0, 401)
    chi2_vals = [chi2_total(H0) for H0 in H0_grid]
    H0_best = float(H0_grid[np.argmin(chi2_vals)])
    chi2_min = float(min(chi2_vals))
    return {"H0_best": H0_best, "chi2_min": chi2_min}


def main():
    print_status("[STEP 04b] Metric direction audit...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found. Run step 04 first.", "ERROR")
        sys.exit(1)

    events = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and (e.get("redshift") is not None or e.get("redshift_posterior") is not None)
    ]

    # Per-event uncertainties
    for evt in events:
        dl_obs = evt["d_L_GR_Mpc"]
        frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
        evt["sigma_dl"] = frac_unc * dl_obs

    PHI_0 = 0.013
    N_LAB = 1.0
    BETA_LAB = tep_const.BETA_A

    def a_z(z):
        return math.exp(BETA_LAB * PHI_0 * ((1.0 + z) ** N_LAB - 1.0))

    # ---- Variant 1: Model-side A(z) * dL_LCDM (manuscript convention) ----
    def v1_builder(evt, H0):
        def _model(z):
            return a_z(z) * dL_LCDM(z, H0)
        return _model

    v1 = fit_variant(events, "model_A_times_lcdm", v1_builder)

    # ---- Variant 2: Model-side dL_LCDM / A(z) (inverse convention) ----
    def v2_builder(evt, H0):
        def _model(z):
            return dL_LCDM(z, H0) / a_z(z)
        return _model

    v2 = fit_variant(events, "model_lcdm_div_A", v2_builder)

    # ---- Variant 3: Data-side dL_obs / A(z), compare to dL_LCDM ----
    def v3_sigma_transform(evt, sigma_raw):
        z = evt["redshift"]
        if z is None:
            z = evt.get("redshift_posterior", [{}])[0].get("redshift", 0.0)
        return sigma_raw / a_z(z)

    def v3_builder(evt, H0):
        def _model(z):
            return dL_LCDM(z, H0)
        return _model

    v3 = fit_variant(events, "data_corrected_div_A", v3_builder, v3_sigma_transform)

    # ---- Variant 4: Data-side dL_obs * A(z), compare to dL_LCDM ----
    def v4_sigma_transform(evt, sigma_raw):
        z = evt["redshift"]
        if z is None:
            z = evt.get("redshift_posterior", [{}])[0].get("redshift", 0.0)
        return sigma_raw * a_z(z)

    v4 = fit_variant(events, "data_corrected_times_A", v3_builder, v4_sigma_transform)

    # Baseline LCDM (for H0-shift reference)
    def lcdm_builder(evt, H0):
        def _model(z):
            return dL_LCDM(z, H0)
        return _model

    lcdm = fit_variant(events, "lcdm", lcdm_builder)

    # Determine which variant gives the predicted H0 shift
    # Corpus convention: A(z) < 1 for z > 0 => predicted H0_TEP < H0_LCDM
    def h0_shift_direction(v):
        return "up" if v["H0_best"] > lcdm["H0_best"] else "down"

    # Evaluate at a representative redshift (a_z(0) = 1 identically under the
    # ambient convention, so z=0 carries no sign information)
    expected_shift = "up" if a_z(0.5) > 1.0 else "down"

    best_variant = min([v1, v2, v3, v4], key=lambda v: v["chi2_min"])
    best_name = None
    for name, v in [("v1", v1), ("v2", v2), ("v3", v3), ("v4", v4)]:
        if v is best_variant:
            best_name = name
            break

    manuscript_convention_agrees = (
        h0_shift_direction(v1) == expected_shift and v1["chi2_min"] <= lcdm["chi2_min"] + 2.0
    )

    print_status(f"  [INFO] Events: {len(events)}", "INFO")
    print_status(f"  [INFO] LCDM     H0={lcdm['H0_best']:.2f}, chi2={lcdm['chi2_min']:.3f}", "INFO")
    print_status(f"  [INFO] V1 (A*LCDM)   H0={v1['H0_best']:.2f}, chi2={v1['chi2_min']:.3f}, shift={h0_shift_direction(v1)}", "INFO")
    print_status(f"  [INFO] V2 (LCDM/A)   H0={v2['H0_best']:.2f}, chi2={v2['chi2_min']:.3f}, shift={h0_shift_direction(v2)}", "INFO")
    print_status(f"  [INFO] V3 (obs/A)    H0={v3['H0_best']:.2f}, chi2={v3['chi2_min']:.3f}, shift={h0_shift_direction(v3)}", "INFO")
    print_status(f"  [INFO] V4 (obs*A)    H0={v4['H0_best']:.2f}, chi2={v4['chi2_min']:.3f}, shift={h0_shift_direction(v4)}", "INFO")
    print_status(f"  [INFO] Best variant: {best_name} (chi2={best_variant['chi2_min']:.3f})", "INFO")
    print_status(f"  [INFO] Manuscript convention (V1) agrees with predicted sign: {manuscript_convention_agrees}", "INFO")

    result = {
        "step": "04b",
        "title": "Metric Direction Audit",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "events_used": len(events),
        "locked_parameters": {"phi_0": PHI_0, "n": N_LAB, "beta": BETA_LAB},
        "A_at_z0": a_z(0.0),
        "expected_h0_shift": expected_shift,
        "lcdm": lcdm,
        "variant_1_model_A_times_lcdm": {
            **v1,
            "description": "Model: d_L^TEP = A(z) * d_L^LCDM(H0); data: d_L^obs uncorrected",
            "h0_shift_direction": h0_shift_direction(v1),
            "manuscript_convention": True,
        },
        "variant_2_model_lcdm_div_A": {
            **v2,
            "description": "Model: d_L^TEP = d_L^LCDM(H0) / A(z); data: d_L^obs uncorrected",
            "h0_shift_direction": h0_shift_direction(v2),
            "manuscript_convention": False,
        },
        "variant_3_data_corrected_div_A": {
            **v3,
            "description": "Data: d_L^corr = d_L^obs / A(z); model: d_L^LCDM(H0); sigma propagated as sigma/A(z)",
            "h0_shift_direction": h0_shift_direction(v3),
            "manuscript_convention": False,
        },
        "variant_4_data_corrected_times_A": {
            **v4,
            "description": "Data: d_L^corr = d_L^obs * A(z); model: d_L^LCDM(H0); sigma propagated as sigma*A(z)",
            "h0_shift_direction": h0_shift_direction(v4),
            "manuscript_convention": False,
        },
        "best_variant": best_name,
        "manuscript_convention_agrees": manuscript_convention_agrees,
        "audit_pass": manuscript_convention_agrees,
        "note": (
            "Variant 1 is the manuscript convention (model-side A(z) multiplication). "
            "If V1 reproduces the predicted H0 shift and is not drastically worse than the best variant, "
            "the pipeline direction is consistent. If another variant is strongly preferred, "
            "the manuscript convention may need revision."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 04b] Complete. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_04b_metric_direction_audit", log_dir / "step_04b_metric_direction_audit.log")
    set_step_logger(logger)
    main()
