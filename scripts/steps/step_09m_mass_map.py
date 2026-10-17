#!/usr/bin/env python3
"""
TEP-LVK Step 09m — Canonical Mass-Map Population Consistency Diagnostic

Rule 16 (tep-rules.md) fixes the mass bookkeeping exactly: LVK templates
measure a detector-frame mass

    m_det = M_tilde * Xi(z_true) = M_tilde / (1 + z_true),

where M_tilde is the physical matter-frame mass and z_true the true
cosmological redshift.  The conventionally reported GR source-frame mass
is scaled by (1+z)^-2 relative to M_tilde.  Combined with the standard-
siren contract Xi = d_L^GW / d_L^EM = 1/(1+z), every measured (d_L, m_src)
pair maps to a TEP matter-frame mass with no free parameters:

    z_L    : the ΛCDM distance-inferred redshift, d_L^ΛCDM(z_L) = d_L^GW
    z_true : solves d_L^EM(z_true)/(1+z_true) = d_L^GW
    m_det  = m_src^reported * (1 + z_L)
    M_tilde = m_det * (1 + z_true) = m_src^reported (1+z_L)(1+z_true)

The primary inversion does not use host associations or a skymap; it
uses GWOSC catalog distance, GR-reported source mass and catalog redshift,
which are correlated summaries of the GW parameter-estimation posterior.
The 65/100/130 M_sun thresholds are descriptive reference values, not
physical ceilings.  The selected high- and low-distance distributions
cannot be compared as identical intrinsic populations without a detection
selection model and a mass/redshift-evolution hypothesis.

A separate host-association scenario replaces z_true by the selected
catalog host redshift while retaining the catalog-inferred z_L in the
reported-to-detector mass conversion. Host assignments were themselves
ranked against the GW distance under an LCDM reference, so the scenario
is conditional and is not a strict eventwise lower bound.

Scope: shape/consistency diagnostic only — no population likelihood and
no selection function. Central catalog summaries are used; split-normal
distance perturbations hold the catalog detector mass fixed and do not
propagate its joint posterior with distance.

Output:
  results/outputs/step_09m_mass_map.json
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
from scripts.utils.canonical_radiation import (
    redshift_provenance, matter_mass_from_catalog_source_mass)
from core.cosmology import CosmologyFLRW

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09m_mass_map.json"
STEP03_OUTPUT = RESULTS_DIR / "step_03_compute_dl_gr.json"
GWTC5_CATALOG = PROJECT_ROOT / "data" / "raw" / "gwtc5" / "gwtc5_event_catalog.json"

# Planck15-like parameters matching the GWTC catalog convention.
H0_CAT = 67.9
OM_CAT = 0.3065

# Chirp-mass reference thresholds (M_sun): the observed BBH population
# edges at ~65 (GW190521-class), ~100 is a generous absolute ceiling,
# ~130 exceeds any plausible stellar-origin binary chirp mass.
THRESHOLDS = (65.0, 100.0, 130.0)

# z-grid extended to 20 so that distance-uncertainty MC draws in the
# high-distance tail (d_L + several sigma_hi) never hit the interpolation
# boundary, where np.interp would silently clamp z_true at the grid edge.
_Z_GRID = np.linspace(1e-4, 20.0, 20000)
_COSMO = CosmologyFLRW(H0=H0_CAT, Om0=OM_CAT)
_DL_GRID = np.array(_COSMO.luminosity_distance(_Z_GRID), dtype=float)
# GW-frame distance map under the canonical contract: d_GW(z) = d_EM(z)/(1+z)
_DGW_GRID = _DL_GRID / (1.0 + _Z_GRID)


def _z_of_d(d_gw):
    """ΛCDM distance-inferred redshift z_L."""
    if not np.isfinite(d_gw) or d_gw <= 0:
        return None
    return float(np.interp(d_gw, _DL_GRID, _Z_GRID))


def _z_true_of_d(d_gw):
    """Canonical-contract matter-frame redshift:
    solve d_L^EM(z)/(1+z) = d_L^GW."""
    if not np.isfinite(d_gw) or d_gw <= 0:
        return None
    return float(np.interp(d_gw, _DGW_GRID, _Z_GRID))


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def main():
    print_status("[STEP 09m] Canonical mass-map population diagnostic...",
                 "PROCESS")

    gw = load_json_safe(GWTC5_CATALOG)
    s3 = load_json_safe(STEP03_OUTPUT)
    if not gw or not s3:
        print_status("  [FAIL] GWTC5 catalog or step_03 output missing.",
                     "ERROR")
        sys.exit(1)

    # Provenance of our analysis events: host/spectroscopic z vs none.
    our = {}
    for e in s3.get("events", []):
        name = e.get("event_name") or e.get("commonName")
        if name:
            our[name] = e
            base = str(name).split("-v")[0]
            our.setdefault(base, e)

    rows = []
    for e in gw.get("events", []):
        name = e.get("event_name") or e.get("commonName")
        if name not in our and (e.get("commonName") or "") not in our:
            continue
        d_gw = e.get("luminosity_distance")
        mc = e.get("chirp_mass_source")
        m1 = e.get("mass_1_source")
        if not d_gw or not mc or mc <= 0:
            continue

        # Asymmetric split-normal distance bounds for MC propagation
        # (GWTC stores lower/upper as +/- offsets from the median).
        d_lo = e.get("luminosity_distance_lower")
        d_hi = e.get("luminosity_distance_upper")
        if d_lo and d_hi and d_lo < 0 < d_hi:
            sig_lo, sig_hi = float(-d_lo), float(d_hi)
        else:
            sig_lo = sig_hi = 0.25 * float(d_gw)

        z_cat = e.get("redshift")
        z_L = float(z_cat) if z_cat and z_cat > 0 else _z_of_d(d_gw)
        z_T = _z_true_of_d(d_gw)
        if z_L is None or z_T is None:
            continue

        m_det = mc * (1.0 + z_L)                       # detector-frame chirp
        m_tilde = matter_mass_from_catalog_source_mass(mc, z_L, z_T)  # matter-frame chirp
        inflation = m_tilde / mc

        m1_tilde = None
        if m1 and m1 > 0:
            m1_tilde = m1 * (1.0 + z_L) * (1.0 + z_T)

        # Host/association-z scenario: z_true measured, not inferred.  Any
        # independently measured redshift counts -- bright-siren host,
        # spectroscopic host, or GLADE+/DESI catalog association.  Only
        # circular redshifts re-derived from the GW distance itself (GWOSC
        # fallback / CIRCULAR provenance) are excluded, since they are not
        # independent measurements.
        host = our.get(name) or our.get(str(name).split("-v")[0]) or {}
        prov = str(host.get("redshift_source") or "")
        z_host = host.get("redshift") if host.get("redshift_source") else None
        m_tilde_hostz = None
        if (z_host and z_host > 0 and
                redshift_provenance(host) in (
                    "independent_bright_siren",
                    "host_catalog_requires_joint_likelihood")):
            # LVK un-redshifted with z_L (distance-inferred), the photon
            # redshift supplies z_true: M_tilde = m_src (1+z_L)(1+z_host).
            # (1+z_host)^2 is exact only if z_L == z_host.
            m_tilde_hostz = float(matter_mass_from_catalog_source_mass(
                mc, z_L, z_host))

        rows.append({
            "event_name": name,
            "d_L_GW_Mpc": float(d_gw),
            "z_L_lcdm_inferred": float(z_L),
            "z_true_canonical": float(z_T),
            "xi_at_z_true": float(1.0 / (1.0 + z_T)),
            "chirp_mass_reported": float(mc),
            "chirp_mass_detector": float(m_det),
            "chirp_mass_matter_canonical": float(m_tilde),
            "mass_inflation_factor": float(inflation),
            "mass_1_matter_canonical": (float(m1_tilde)
                                        if m1_tilde else None),
            "dl_sig_lo": float(sig_lo),
            "dl_sig_hi": float(sig_hi),
            "redshift_provenance": prov or "gw_distance_inferred",
            "chirp_mass_matter_hostz_scenario": m_tilde_hostz,
        })

    if len(rows) < 5:
        print_status(f"  [FAIL] Only {len(rows)} events with masses.", "ERROR")
        sys.exit(1)

    m_tilde_arr = np.array([r["chirp_mass_matter_canonical"] for r in rows])
    m_rep_arr = np.array([r["chirp_mass_reported"] for r in rows])
    zT_arr = np.array([r["z_true_canonical"] for r in rows])
    zL_arr = np.array([r["z_L_lcdm_inferred"] for r in rows])
    inf_arr = np.array([r["mass_inflation_factor"] for r in rows])
    det_arr = np.array([r["chirp_mass_detector"] for r in rows])
    d_arr = np.array([r["d_L_GW_Mpc"] for r in rows])
    h0_sensitivity = {}
    for h0 in (56.0, 66.7, H0_CAT):
        cosmo_h = CosmologyFLRW(H0=h0, Om0=OM_CAT)
        dgw_h = np.asarray(cosmo_h.luminosity_distance(_Z_GRID)) / (1.0 + _Z_GRID)
        z_h = np.interp(d_arr, dgw_h, _Z_GRID)
        mt_h = det_arr * (1.0 + z_h)
        h0_sensitivity[f"H0_{h0:g}"] = {
            "median_matter_chirp": float(np.median(mt_h)),
            "fraction_gt65": float(np.mean(mt_h > 65)),
            "fraction_high_zL_gt65": float(np.mean(mt_h[zL_arr >= 0.3] > 65)),
            "maximum_matter_chirp": float(np.max(mt_h)),
        }

    frac = {f"gt_{int(t)}": float(np.mean(m_tilde_arr > t))
            for t in THRESHOLDS}
    n_over = {f"gt_{int(t)}": int(np.sum(m_tilde_arr > t))
              for t in THRESHOLDS}

    from scipy.stats import spearmanr, ks_2samp
    rho_mt_z, p_mt_z = spearmanr(zT_arr, m_tilde_arr)
    rho_rep_z, p_rep_z = spearmanr(zL_arr, m_rep_arr)

    # ---- Population-stationarity null ----------------------------------
    # At low z_L the mass multiplier still has a median of about 1.46;
    # the reported-mass distribution there is not an intrinsic-population
    # anchor. Under a stationary intrinsic chirp-mass function the high-z
    # distribution would match only after redshift-dependent detection
    # selection is modeled; the KS comparison is descriptive, not calibrated.
    Z_SPLIT = 0.3
    low_rep = m_rep_arr[zL_arr < Z_SPLIT]
    low_mt = m_tilde_arr[zL_arr < Z_SPLIT]
    hi_rep = m_rep_arr[zL_arr >= Z_SPLIT]
    hi_mt = m_tilde_arr[zL_arr >= Z_SPLIT]
    pop_null = {
        "z_split": Z_SPLIT,
        "n_low": int(len(low_rep)),
        "n_high": int(len(hi_rep)),
        "lowz_frac_reported_gt_65": float(np.mean(low_rep > 65)),
        "lowz_frac_matter_gt_65": float(np.mean(low_mt > 65)),
        "hiz_frac_reported_gt_65": float(np.mean(hi_rep > 65)),
        "hiz_frac_matter_gt_65": float(np.mean(hi_mt > 65)),
        "lowz_median_mass_inflation": float(np.median(inf_arr[zL_arr < Z_SPLIT])),
        "note": ("KS p-value assumes independently sampled, identically "
                 "distributed detected masses. That assumption is not "
                 "satisfied under GW mass-dependent selection and possible "
                 "source-population evolution; p describes the observed "
                 "catalog split only, not contract-exclusion significance."),
        "inference_scope": ("Uncorrected two-sample KS on observed, differently "
                            "selected distributions; its p-value is not a "
                            "population-stationarity or TEP-exclusion p-value."),
    }
    if len(low_rep) >= 5 and len(hi_rep) >= 5:
        ks_stat, ks_p = ks_2samp(low_rep, hi_mt)
        ks_stat_r, ks_p_r = ks_2samp(low_rep, hi_rep)
        pop_null["ks_lowz_intrinsic_vs_hiz_matter"] = float(ks_stat)
        pop_null["ks_pvalue"] = float(ks_p)
        pop_null["ks_lowz_vs_hiz_reported_control"] = float(ks_stat_r)
        pop_null["ks_pvalue_control"] = float(ks_p_r)

    # ---- Distance-uncertainty propagation ------------------------------
    # Split-normal sensitivity draws on each event's luminosity_distance:
    # hold the waveform detector-frame mass fixed, re-map d_L -> z_T,
    # and collect the fraction >65 and median; joint mass-distance
    # posteriors and detection selection are unavailable here.
    rng = np.random.default_rng(20261010)
    NMC = 4000
    mc_frac65 = np.empty(NMC)
    mc_med = np.empty(NMC)
    mc_outside_grid = 0
    slo = np.array([r["dl_sig_lo"] for r in rows])
    shi = np.array([r["dl_sig_hi"] for r in rows])
    for i in range(NMC):
        u = rng.standard_normal(len(rows))
        d_draw = np.where(u < 0, d_arr + u * slo, d_arr + u * shi)
        ok = (d_draw >= _DGW_GRID[0]) & (d_draw <= _DGW_GRID[-1])
        mc_outside_grid += int(np.count_nonzero((d_draw > 0) & ~ok))
        zT_d = np.interp(d_draw[ok], _DGW_GRID, _Z_GRID)
        mt_d = det_arr[ok] * (1.0 + zT_d)
        if ok.sum() < 5:
            mc_frac65[i] = np.nan
            mc_med[i] = np.nan
        else:
            mc_frac65[i] = np.mean(mt_d > 65)
            mc_med[i] = np.median(mt_d)
    dist_mc = {
        "n_mc": NMC,
        "n_positive_draws_outside_inversion_grid": mc_outside_grid,
        "note": ("Split-normal distance perturbations at fixed catalog detector mass; "
                 "positive draws outside the inversion grid are omitted, "
                 "not clamped. No joint mass-distance posterior or detection "
                 "selection function is propagated. Quantiles are conditional "
                 "sensitivity checks, not population credible intervals."),
        "frac_gt65_p16": float(np.nanpercentile(mc_frac65, 16)),
        "frac_gt65_p50": float(np.nanpercentile(mc_frac65, 50)),
        "frac_gt65_p84": float(np.nanpercentile(mc_frac65, 84)),
        "frac_gt65_p025": float(np.nanpercentile(mc_frac65, 2.5)),
        "frac_gt65_p975": float(np.nanpercentile(mc_frac65, 97.5)),
        "median_matter_p16": float(np.nanpercentile(mc_med, 16)),
        "median_matter_p50": float(np.nanpercentile(mc_med, 50)),
        "median_matter_p84": float(np.nanpercentile(mc_med, 84)),
    }

    # ---- Association-z scenario summary --------------------------------
    # Complementary bound: for events with an independently measured host
    # redshift, z_true = z_host directly (the photon z is immune to the
    # distance map), so M_tilde = m_src * (1+z_L)(1+z_host).  This quantifies
    # the matter-mass inflation implied if the associations are trusted,
    # and brackets the distance-inferred column.
    hostz = np.array([r["chirp_mass_matter_hostz_scenario"]
                      for r in rows if
                      r["chirp_mass_matter_hostz_scenario"] is not None],
                     dtype=float)
    hostz_summary = {
        "n_events": int(len(hostz)),
        "chirp_mass_matter_median": (float(np.median(hostz))
                                   if len(hostz) else None),
        "chirp_mass_matter_max": (float(hostz.max()) if len(hostz) else None),
        "fraction_matter_chirp_over_threshold": (
            {f"gt_{int(t)}": float(np.mean(hostz > t)) for t in THRESHOLDS}
            if len(hostz) else None),
    }

    worst = sorted(rows, key=lambda r: -r["chirp_mass_matter_canonical"])[:8]
    for r in worst:
        print_status(
            f"  {r['event_name']}: zL={r['z_L_lcdm_inferred']:.2f} "
            f"zT={r['z_true_canonical']:.2f} "
            f"Mc_rep={r['chirp_mass_reported']:.1f} -> "
            f"Mc_matter={r['chirp_mass_matter_canonical']:.0f}", "INFO")

    print_status(
        f"  matter-frame chirp mass: median {np.median(m_tilde_arr):.0f} "
        f"max {m_tilde_arr.max():.0f} M_sun; "
        f"frac>65={frac['gt_65']:.2f} frac>100={frac['gt_100']:.2f}",
        "INFO")

    result = {
        "step": "09m",
        "title": "Canonical Mass-Map Population Consistency Diagnostic",
        "status": "DIAGNOSTIC_SHAPE_TEST_NOT_A_LIKELIHOOD",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methodology": {
            "maps": {
                "z_L": "d_L^LCDM(z_L) = d_L^GW (the catalog/distance-inferred z)",
                "z_true": "d_L^EM(z_true)/(1+z_true) = d_L^GW (canonical contract)",
                "m_det": "m_src_reported * (1+z_L)  [LVK un-redshifting undone]",
                "M_tilde": "m_det * (1+z_true) = m_src * (1+z_L)(1+z_true)",
                "host_z_scenario": ("for events with an independently "
                                    "measured host redshift (bright siren, "
                                    "spectroscopic host, or GLADE+/DESI "
                                    "association) z_true = z_host: "
                                    "M_tilde = m_src * (1+z_L)(1+z_host)"),
            },
            "rule16": ("m_det = M_tilde/(1+z_true); m_src^GR = M_tilde/(1+z)^2 "
                       "(tep-rules.md Rule 16, implemented in "
                       "scripts/utils/canonical_radiation.py)"),
            "cosmology": {"H0": H0_CAT, "Omega_m": OM_CAT,
                          "note": "Planck15-like, matching the GWTC convention"},
            "input_provenance": ("The primary inversion does not use host "
                                 "galaxies or skymaps. It uses GWOSC "
                                 "catalog distance, GR source mass, and "
                                 "catalog redshift inferred from distance "
                                 "under a reference cosmology; these are "
                                 "correlated posterior summaries."),
            "scope": ("Selected-sample shape diagnostic only. No detection "
                      "selection or intrinsic-population likelihood is fit; "
                      "65/100/130 solar masses are descriptive thresholds, "
                      "not proven physical chirp-mass ceilings."),
        },
        "n_events": len(rows),
        "summary": {
            "z_L_median": float(np.median(zL_arr)),
            "z_true_median": float(np.median(zT_arr)),
            "z_true_max": float(zT_arr.max()),
            "chirp_mass_reported_median": float(np.median(m_rep_arr)),
            "chirp_mass_matter_median": float(np.median(m_tilde_arr)),
            "chirp_mass_matter_p90": float(np.percentile(m_tilde_arr, 90)),
            "chirp_mass_matter_max": float(m_tilde_arr.max()),
            "mass_inflation_median": float(np.median(inf_arr)),
            "fraction_matter_chirp_over_threshold": frac,
            "n_matter_chirp_over_threshold": n_over,
            "spearman_matterMass_vs_zTrue": float(rho_mt_z),
            "spearman_matterMass_vs_zTrue_p": float(p_mt_z),
            "spearman_reportedMass_vs_zL": float(rho_rep_z),
            "spearman_reportedMass_vs_zL_p": float(p_rep_z),
        },
        "population_stationarity_null": pop_null,
        "h0_distance_map_sensitivity": h0_sensitivity,
        "distance_uncertainty_propagation": dist_mc,
        "association_z_scenario": hostz_summary,
        "association_z_scenario_caveat": (
            "Host redshifts are selected through a LCDM-referenced distance "
            "kernel and track z_L, so their associations are not verified "
            "independent z_true measurements. This is a conditional "
            "alternative scenario, not an eventwise lower bound (some "
            "selected host redshifts exceed the inverted z_true)."),
        "interpretation": (
            "Under the canonical contract (Xi=1/(1+z)) the waveform-measured "
            "mass is scaled DOWN relative to the true matter-frame mass by "
            "Xi, and the reported source mass by Xi^2. Re-inverting the "
            "observed (d_L, m_src) pairs pushes a substantial fraction of "
            "the dark-siren population to matter-frame chirp masses well "
            "above the illustrative 65 M_sun threshold and part of it "
            "above 100 M_sun. These are diagnostic tail counts, not "
            "physically forbidden chirp masses. The inversion needs no "
            "host assignment, but depends on a stipulated matter-frame "
            "distance history and catalog posterior summaries. In the "
            "selected sample 0% of lower-z_L and 55% of higher-z_L "
            "events cross 65 M_sun after the map. The descriptive KS "
            "statistic is 1.0 (iid-catalog p about 2e-12), but even the "
            "reported masses have KS about 0.78 across that split: "
            "mass-dependent detection and intrinsic evolution have not "
            "been modeled. The low-z group has median mass multiplier "
            "about 1.46 and is not a near-identity intrinsic-population "
            "anchor. The GWTC distance-only split-normal perturbation "
            "gives frac>65 around 0.26 [0.19-0.33, central 95%], "
            "conditional on fixed catalog detector masses and ignoring "
            "their joint distance correlation. Neither the KS tail probability nor "
            "these sensitivity quantiles exclude the canonical contract "
            "without a joint waveform and selection-corrected "
            "population likelihood. The association-z alternative "
            "is conditioned on a GR-distance-weighted host catalog."
        ),
        "events": rows,
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 09m] Complete. Output: {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09m_mass_map",
                       log_dir / "step_09m_mass_map.log")
    set_step_logger(logger)
    main()
