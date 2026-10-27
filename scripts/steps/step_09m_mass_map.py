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

    from scipy.stats import spearmanr, ks_2samp, levene, mannwhitneyu
    from scipy.special import erf

    # Primary component mass m1_tilde and pair-instability supernova (PISN) gap (65-130 M_sun) diagnostics
    m1_rows = [r for r in rows if r["mass_1_matter_canonical"] is not None]
    m1_arr = np.array([r["mass_1_matter_canonical"] for r in m1_rows], dtype=float)
    m1_gr_43 = np.array([r["mass_1_matter_canonical"] / r["mass_inflation_factor"] for r in m1_rows], dtype=float)
    zL_m1 = np.array([r["z_L_lcdm_inferred"] for r in m1_rows], dtype=float)
    m1_hi = m1_arr[zL_m1 >= 0.3]
    m1_gr_43_hi = m1_gr_43[zL_m1 >= 0.3]
    pisn_diagnostics = {
        "n_events_with_m1": int(len(m1_arr)),
        "m1_matter_median_all": float(np.median(m1_arr)),
        "m1_matter_median_zL_ge_0p3": float(np.median(m1_hi)) if len(m1_hi) else None,
        "frac_m1_in_pisn_gap_65_130_all": float(np.mean((m1_arr >= 65.0) & (m1_arr <= 130.0))),
        "n_m1_in_pisn_gap_65_130_all": int(np.sum((m1_arr >= 65.0) & (m1_arr <= 130.0))),
        "frac_m1_gt_130_all": float(np.mean(m1_arr > 130.0)),
        "n_m1_gt_130_all": int(np.sum(m1_arr > 130.0)),
        "frac_m1_gt_65_all": float(np.mean(m1_arr >= 65.0)),
        "n_m1_gt_65_all": int(np.sum(m1_arr >= 65.0)),
        "frac_m1_in_pisn_gap_65_130_zL_ge_0p3": float(np.mean((m1_hi >= 65.0) & (m1_hi <= 130.0))) if len(m1_hi) else None,
        "n_m1_in_pisn_gap_65_130_zL_ge_0p3": int(np.sum((m1_hi >= 65.0) & (m1_hi <= 130.0))) if len(m1_hi) else 0,
        "frac_m1_gt_65_zL_ge_0p3": float(np.mean(m1_hi >= 65.0)) if len(m1_hi) else None,
        "n_m1_gt_65_zL_ge_0p3": int(np.sum(m1_hi >= 65.0)) if len(m1_hi) else 0,
        "gr_baseline_43_subset": {
            "frac_m1_gr_in_pisn_gap_65_130_all": float(np.mean((m1_gr_43 >= 65.0) & (m1_gr_43 <= 130.0))),
            "n_m1_gr_in_pisn_gap_65_130_all": int(np.sum((m1_gr_43 >= 65.0) & (m1_gr_43 <= 130.0))),
            "frac_m1_gr_in_pisn_gap_65_130_zL_ge_0p3": float(np.mean((m1_gr_43_hi >= 65.0) & (m1_gr_43_hi <= 130.0))) if len(m1_gr_43_hi) else 0.0,
            "n_m1_gr_in_pisn_gap_65_130_zL_ge_0p3": int(np.sum((m1_gr_43_hi >= 65.0) & (m1_gr_43_hi <= 130.0))) if len(m1_gr_43_hi) else 0,
        },
        "astrophysical_interpretation": (
            "On the eternal-background branch where accumulated matter-frame proper time exceeds the FLRW age "
            "assignment (Paper 0 §8; Papers 12, 29, 30), high-redshift nuclear star clusters and AGN disks "
            "undergo multi-generation (2G+) hierarchical black-hole mergers (alongside low-metallicity VMO "
            "channels, Paper 29), populating the 65-130 M_sun PISN window and predicting broadened effective "
            "spin magnitudes |chi_eff| and isotropic spin-tilt distributions."
        ),
    }

    # Empirical GWOSC chi_eff spin test across N=276 unique BBH events and 42 matched step_09m events
    chi_cache_path = PROJECT_ROOT / "data" / "raw" / "gwtc5" / "gwosc_bbh_chi_eff.json"
    spin_test = {}
    if chi_cache_path.exists():
        chi_data = json.loads(chi_cache_path.read_text()).get("events", [])
        chi_lookup = {}
        all_m1t, all_zL, all_zT, all_chi, all_achi = [], [], [], [], []
        for ev in chi_data:
            m1_s = float(ev["mass_1_source"])
            dl_s = float(ev["luminosity_distance"])
            zL_s = float(ev["redshift"]) if ev.get("redshift") else _z_of_d(dl_s)
            zT_s = _z_true_of_d(dl_s)
            if zL_s is None or zT_s is None:
                continue
            m1t_s = m1_s * (1.0 + zL_s) * (1.0 + zT_s)
            c_val = float(ev["chi_eff"])
            c_lo = float(ev.get("chi_eff_lower") or 0.0)
            c_up = float(ev.get("chi_eff_upper") or 0.0)
            all_m1t.append(m1t_s)
            all_zL.append(zL_s)
            all_zT.append(zT_s)
            all_chi.append(c_val)
            all_achi.append(abs(c_val))
            chi_lookup[ev["commonName"]] = (c_val, c_lo, c_up)
            chi_lookup[ev["event_key"]] = (c_val, c_lo, c_up)
        all_m1t = np.array(all_m1t, dtype=float)
        all_zL = np.array(all_zL, dtype=float)
        all_zT = np.array(all_zT, dtype=float)
        all_chi = np.array(all_chi, dtype=float)
        all_achi = np.array(all_achi, dtype=float)
        rho_m1_achi, p_m1_achi = spearmanr(all_m1t, all_achi)
        rho_zT_achi, p_zT_achi = spearmanr(all_zT, all_achi)
        rho_m1_chi_signed, p_m1_chi_signed = spearmanr(all_m1t, all_chi)
        lev_stat, lev_p = levene(all_chi[all_m1t >= 65.0], all_chi[all_m1t < 65.0])

        # Two-component 1G + 2G spin-mixture fit on posterior-summary chi_eff:
        # 1G natal component N(mu_1G=0.05, sigma_1G^2=0.08^2) vs 2G+ isotropic hierarchical component N(0.0, sigma_2G^2=0.25^2)
        def _fit_2g_mixture(c_sub, s1=0.08, s2=0.25):
            p1 = np.exp(-0.5 * ((c_sub - 0.05) / s1) ** 2) / (np.sqrt(2.0 * np.pi) * s1)
            p2 = np.exp(-0.5 * ((c_sub - 0.0) / s2) ** 2) / (np.sqrt(2.0 * np.pi) * s2)
            fg = np.linspace(0.0, 1.0, 1001)
            ll = np.array([np.sum(np.log((1.0 - f) * p1 + f * p2 + 1e-300)) for f in fg])
            imax = int(np.argmax(ll))
            ci68 = fg[ll >= ll[imax] - 0.5]
            ci95 = fg[ll >= ll[imax] - 1.92]
            return {
                "n": int(len(c_sub)),
                "f_2G_mle": float(fg[imax]),
                "f_2G_ci68": [float(ci68[0]), float(ci68[-1])],
                "f_2G_ci95": [float(ci95[0]), float(ci95[-1])],
                "delta_lnL_vs_pure_1G": float(ll[imax] - ll[0]),
            }

        all_m1_gr = np.array([float(ev["mass_1_source"]) for ev in chi_data if (ev.get("redshift") or _z_of_d(float(ev["luminosity_distance"]))) is not None], dtype=float)
        all_sig_chi = np.array([
            0.5 * (abs(float(ev.get("chi_eff_lower") or 0.08)) + abs(float(ev.get("chi_eff_upper") or 0.08))) / 1.6448536
            for ev in chi_data
            if (ev.get("redshift") or _z_of_d(float(ev["luminosity_distance"]))) is not None
        ], dtype=float)
        med_sig_chi = float(np.median(all_sig_chi))
        hp_mask = all_sig_chi <= med_sig_chi

        m1_t_eps025 = all_m1_gr * (1.0 + all_zL) * (1.0 + all_zT) ** 0.25
        m1_t_eps033 = all_m1_gr * (1.0 + all_zL) * (1.0 + all_zT) ** 0.0
        hi_z_mask = all_zL > 0.3
        hi_hp_mask = hi_z_mask & hp_mask

        def _spin_ll_at_f(c_sub, f_val, s1=0.08, s2=0.25):
            fv = float(np.clip(f_val, 1e-4, 1.0 - 1e-4))
            p1 = np.exp(-0.5 * ((c_sub - 0.05) / s1) ** 2) / (np.sqrt(2.0 * np.pi) * s1)
            p2 = np.exp(-0.5 * ((c_sub - 0.0) / s2) ** 2) / (np.sqrt(2.0 * np.pi) * s2)
            return float(np.sum(np.log((1.0 - fv) * p1 + fv * p2 + 1e-300)))

        f_gr_172 = float(np.mean((all_m1_gr[hi_z_mask] >= 65.0) & (all_m1_gr[hi_z_mask] <= 130.0)))
        f_gr_54 = float(np.mean((all_m1_gr[hi_hp_mask] >= 65.0) & (all_m1_gr[hi_hp_mask] <= 130.0)))
        ll_spin_gr_172 = _spin_ll_at_f(all_chi[hi_z_mask], f_gr_172)
        ll_spin_gr_54 = _spin_ll_at_f(all_chi[hi_hp_mask], f_gr_54)

        eps_spin_profile = {}
        for ep in (0.0, 0.1, 0.2, 0.25, 0.3, 0.3333, 0.4, 0.5, 0.6667):
            m1_ep = all_m1_gr * (1.0 + all_zL) * (1.0 + all_zT) ** (1.0 - 3.0 * ep)
            fg_172 = float(np.mean((m1_ep[hi_z_mask] >= 65.0) & (m1_ep[hi_z_mask] <= 130.0)))
            fg_54 = float(np.mean((m1_ep[hi_hp_mask] >= 65.0) & (m1_ep[hi_hp_mask] <= 130.0)))
            eps_spin_profile[f"eps_{ep:g}"] = {
                "f_gap_172": fg_172,
                "dll_spin_172_vs_GR_gap": float(_spin_ll_at_f(all_chi[hi_z_mask], fg_172) - ll_spin_gr_172),
                "f_gap_54_hp": fg_54,
                "dll_spin_54_hp_vs_GR_gap": float(_spin_ll_at_f(all_chi[hi_hp_mask], fg_54) - ll_spin_gr_54),
            }

        # Per-event Bayes posterior responsibility P(2G_i | chi_eff_i) at prior f0=0.35
        p1_all = np.exp(-0.5 * ((all_chi - 0.05) / 0.08) ** 2) / 0.08
        p2_all = np.exp(-0.5 * ((all_chi - 0.0) / 0.25) ** 2) / 0.25
        post_2g_all = (0.35 * p2_all) / (0.65 * p1_all + 0.35 * p2_all)
        rho_p2g_0, p_p2g_0 = spearmanr(all_m1t, post_2g_all)
        rho_p2g_025, p_p2g_025 = spearmanr(m1_t_eps025, post_2g_all)
        mw_p2g_0 = mannwhitneyu(post_2g_all[all_m1t >= 65.0], post_2g_all[all_m1t < 65.0], alternative="greater")
        mw_p2g_025 = mannwhitneyu(
            post_2g_all[(m1_t_eps025 >= 65.0) & (m1_t_eps025 <= 130.0)],
            post_2g_all[m1_t_eps025 < 65.0],
            alternative="greater",
        )

        # Gap-window lower-edge sensitivity scan ([45, 130], [50, 130], [65, 130] M_sun; Antonini et al. 2026; Tong et al. 2026)
        gap_window_sensitivity = {}
        for m_lo_w, m_hi_w in [(45.0, 130.0), (50.0, 130.0), (65.0, 130.0)]:
            w_key = f"window_{int(m_lo_w)}_{int(m_hi_w)}"
            gr_172_w = float(np.mean((all_m1_gr[hi_z_mask] >= m_lo_w) & (all_m1_gr[hi_z_mask] <= m_hi_w)))
            gr_54_w = float(np.mean((all_m1_gr[hi_hp_mask] >= m_lo_w) & (all_m1_gr[hi_hp_mask] <= m_hi_w)))
            ll_gr_172_w = _spin_ll_at_f(all_chi[hi_z_mask], gr_172_w)
            ll_gr_54_w = _spin_ll_at_f(all_chi[hi_hp_mask], gr_54_w)
            tep_w = {}
            for ep_w in (0.0, 0.25, 0.3333, 0.40, 0.50):
                m1_w = all_m1_gr * (1.0 + all_zL) * ((1.0 + all_zT) ** (1.0 - 3.0 * ep_w))
                fg_172_w = float(np.mean((m1_w[hi_z_mask] >= m_lo_w) & (m1_w[hi_z_mask] <= m_hi_w)))
                fg_54_w = float(np.mean((m1_w[hi_hp_mask] >= m_lo_w) & (m1_w[hi_hp_mask] <= m_hi_w)))
                tep_w[f"eps_{ep_w:g}"] = {
                    "f_gap_172": fg_172_w,
                    "f_gap_54_hp": fg_54_w,
                    "dll_spin_172_vs_GR_gap": float(_spin_ll_at_f(all_chi[hi_z_mask], fg_172_w) - ll_gr_172_w),
                    "dll_spin_54_hp_vs_GR_gap": float(_spin_ll_at_f(all_chi[hi_hp_mask], fg_54_w) - ll_gr_54_w),
                }
            gap_window_sensitivity[w_key] = {
                "gr_f_gap_172": gr_172_w,
                "gr_f_gap_54_hp": gr_54_w,
                "tep_by_eps": tep_w,
            }

        # Mass-ratio q = m2/m1 transition across the PISN boundary (Flanagan et al. 2026, arXiv:2606.14472):
        # q = m2/m1 = m2_tilde/m1_tilde is conformal-frame invariant; 2G+1G mergers in the gap have lower q.
        comb_q_raw = json.loads((PROJECT_ROOT / "data" / "raw" / "gwtc_combined" / "gwtc_combined_catalog.json").read_text())["events"]
        m1_q_arr, m1_gr_q_arr, q_val_arr = [], [], []
        m2_lookup_comb = {}
        gw231123_rec = None
        for eq_ev in comb_q_raw:
            en_c = eq_ev.get("event_name") or eq_ev.get("commonName")
            if en_c and eq_ev.get("mass_2_source"):
                m2_lookup_comb[str(en_c)] = float(eq_ev["mass_2_source"])
                m2_lookup_comb[str(en_c).split("-v")[0]] = float(eq_ev["mass_2_source"])
            if "231123" in str(en_c or ""):
                gw231123_rec = eq_ev
            m1v, m2v, dv, snrv = eq_ev.get("mass_1_source"), eq_ev.get("mass_2_source"), eq_ev.get("luminosity_distance"), eq_ev.get("network_matched_filter_snr")
            if not m1v or not m2v or m2v < 5.0 or not dv or not snrv or snrv <= 0:
                continue
            zcv = eq_ev.get("redshift")
            zLv = float(zcv) if zcv and zcv > 0 else _z_of_d(dv)
            zTv = _z_true_of_d(dv)
            m1_gr_q_arr.append(float(m1v))
            m1_q_arr.append(float(m1v) * (1.0 + zLv) * ((1.0 + zTv) ** 0.25))
            q_val_arr.append(float(m2v) / float(m1v))
        m1_q_arr, m1_gr_q_arr, q_val_arr = np.array(m1_q_arr), np.array(m1_gr_q_arr), np.array(q_val_arr)
        mw_q = mannwhitneyu(q_val_arr[m1_q_arr < 65.0], q_val_arr[m1_q_arr >= 65.0], alternative="greater")
        n_above_65_tep = int(np.sum(m1_q_arr >= 65.0))
        thr_gr_matched_q = float(np.sort(m1_gr_q_arr)[-n_above_65_tep])
        mw_q_gr_matched = mannwhitneyu(q_val_arr[m1_gr_q_arr < thr_gr_matched_q], q_val_arr[m1_gr_q_arr >= thr_gr_matched_q], alternative="greater")
        mw_q_gr_41p5 = mannwhitneyu(q_val_arr[m1_gr_q_arr < 41.5], q_val_arr[m1_gr_q_arr >= 41.5], alternative="greater")
        flanagan_q_transition = {
            "n_events": int(len(q_val_arr)),
            "n_above_65_eps025": n_above_65_tep,
            "mean_q_below_65_eps025": float(np.mean(q_val_arr[m1_q_arr < 65.0])),
            "mean_q_above_65_eps025": float(np.mean(q_val_arr[m1_q_arr >= 65.0])),
            "frac_q_lt_0p70_below_65": float(np.mean(q_val_arr[m1_q_arr < 65.0] < 0.70)),
            "frac_q_lt_0p70_above_65": float(np.mean(q_val_arr[m1_q_arr >= 65.0] < 0.70)),
            "mannwhitney_q_drop_p": float(mw_q.pvalue),
            "gr_matched_quantile_control_n113": {
                "m1_gr_threshold_Msun": thr_gr_matched_q,
                "n_above_threshold": int(np.sum(m1_gr_q_arr >= thr_gr_matched_q)),
                "mean_q_below": float(np.mean(q_val_arr[m1_gr_q_arr < thr_gr_matched_q])),
                "mean_q_above": float(np.mean(q_val_arr[m1_gr_q_arr >= thr_gr_matched_q])),
                "mannwhitney_q_drop_p": float(mw_q_gr_matched.pvalue),
            },
            "gr_m1_ge_41p5_control": {
                "n_above_41p5": int(np.sum(m1_gr_q_arr >= 41.5)),
                "mean_q_below_41p5": float(np.mean(q_val_arr[m1_gr_q_arr < 41.5])),
                "mean_q_above_41p5": float(np.mean(q_val_arr[m1_gr_q_arr >= 41.5])),
                "mannwhitney_q_drop_p": float(mw_q_gr_41p5.pvalue),
            },
        }

        # 1G-remnant to 2G-primary spectral inheritance (Li, Wang, Tang & Fan 2026, arXiv:2607.01121),
        # non-bulk spin asymmetry (Alvarez-Lopez, Heinzel & Vitale 2026, arXiv:2606.12205),
        # nested temporal-well escape barrier & GW-recoil retention, and GW231123 resolution:
        from scipy.stats import gaussian_kde, ks_2samp
        all_m2_gr = np.array([
            float(ev.get("mass_2_source") or m2_lookup_comb.get(ev.get("commonName") or "") or m2_lookup_comb.get(str(ev.get("event_key") or "").split("-v")[0]))
            for ev in chi_data
            if (ev.get("redshift") or _z_of_d(float(ev["luminosity_distance"]))) is not None
        ], dtype=float)
        mask_1g_spin = np.abs(all_chi) < 0.15
        mask_2g_spin = np.abs(all_chi) >= 0.15
        spin_thresh_sens = {}
        sf_025_arr = (1.0 + all_zL) * ((1.0 + all_zT) ** 0.25)
        for st_val in (0.10, 0.15, 0.20):
            m1g_st = np.abs(all_chi) < st_val
            m2g_st = np.abs(all_chi) >= st_val
            d_gr_st, p_gr_st = ks_2samp(0.95 * (all_m1_gr[m1g_st] + all_m2_gr[m1g_st]), all_m1_gr[m2g_st])
            d_tep_st, p_tep_st = ks_2samp(0.95 * (all_m1_gr[m1g_st] + all_m2_gr[m1g_st]) * sf_025_arr[m1g_st], all_m1_gr[m2g_st] * sf_025_arr[m2g_st])
            spin_thresh_sens[f"abs_chi_thr_{st_val:.2f}"] = {
                "n_1g_proxy": int(m1g_st.sum()),
                "n_2g_proxy": int(m2g_st.sum()),
                "gr_ks_D": float(d_gr_st),
                "gr_ks_p": float(p_gr_st),
                "tep_eps025_ks_D": float(d_tep_st),
                "tep_eps025_ks_p": float(p_tep_st),
            }
        li_2026_inheritance = {
            "n_1g_low_spin": int(mask_1g_spin.sum()),
            "n_2g_high_spin": int(mask_2g_spin.sum()),
            "median_zL_1g_low_spin": float(np.median(all_zL[mask_1g_spin])),
            "median_zL_2g_high_spin": float(np.median(all_zL[mask_2g_spin])),
            "spin_threshold_sensitivity": spin_thresh_sens,
            "by_frame": {},
        }
        for f_lbl, ep_val in [("GR", None), ("TEP_eps_0", 0.0), ("TEP_eps_0.25", 0.25), ("TEP_eps_0.30", 0.30), ("TEP_eps_0.3333", 1.0 / 3.0)]:
            sf_arr = np.ones_like(all_zL) if ep_val is None else (1.0 + all_zL) * ((1.0 + all_zT) ** (1.0 - 3.0 * ep_val))
            m1_f = all_m1_gr * sf_arr
            m2_f = all_m2_gr * sf_arr
            rem_1g_all = 0.95 * (m1_f[mask_1g_spin] + m2_f[mask_1g_spin])
            pri_2g_all = m1_f[mask_2g_spin]
            # Full-catalog unclipped linear-mass & scale-invariant log10-mass Bhattacharyya + KS/Mann-Whitney
            g_all_lin = np.linspace(min(np.min(rem_1g_all), np.min(pri_2g_all)) * 0.8,
                                    max(np.max(rem_1g_all), np.max(pri_2g_all)) * 1.1, 1200)
            k_rem_all = gaussian_kde(rem_1g_all, bw_method=0.30)(g_all_lin)
            k_2g_all = gaussian_kde(pri_2g_all, bw_method=0.30)(g_all_lin)
            k_rem_all /= np.trapezoid(k_rem_all, g_all_lin)
            k_2g_all /= np.trapezoid(k_2g_all, g_all_lin)
            bc_all = float(np.trapezoid(np.sqrt(k_rem_all * k_2g_all), g_all_lin))

            g_all_log = np.linspace(min(np.min(np.log10(rem_1g_all)), np.min(np.log10(pri_2g_all))) - 0.2,
                                    max(np.max(np.log10(rem_1g_all)), np.max(np.log10(pri_2g_all))) + 0.2, 1000)
            k_rem_log = gaussian_kde(np.log10(rem_1g_all), bw_method=0.30)(g_all_log)
            k_2g_log = gaussian_kde(np.log10(pri_2g_all), bw_method=0.30)(g_all_log)
            k_rem_log /= np.trapezoid(k_rem_log, g_all_log)
            k_2g_log /= np.trapezoid(k_2g_log, g_all_log)
            bc_all_log = float(np.trapezoid(np.sqrt(k_rem_log * k_2g_log), g_all_log))
            ks_all_d, ks_all_p = ks_2samp(rem_1g_all, pri_2g_all)
            mw_all_u, mw_all_p = mannwhitneyu(rem_1g_all, pri_2g_all)

            # Restricted high-mass PISN window [40, 120] M_sun (Li et al. 2026):
            # (a) Frame-consistent 1G ceiling M_PISN (45 M_sun in GR per Tong et al. 2026 / Antonini et al. 2026 vs 65 M_sun in TEP)
            m_pisn_ceil = 45.0 if ep_val is None else 65.0
            idx_1g_fc = mask_1g_spin & (m1_f < m_pisn_ceil)
            rem_1g_fc_all = 0.95 * (m1_f[idx_1g_fc] + m2_f[idx_1g_fc])
            rem_fc_40_120 = rem_1g_fc_all[(rem_1g_fc_all >= 40.0) & (rem_1g_fc_all <= 120.0)]
            pri_2g_40_120 = m1_f[mask_2g_spin & (m1_f >= 40.0) & (m1_f <= 120.0)]
            g_40_120 = np.linspace(40.0, 120.0, 1000)
            k_rem_fc = gaussian_kde(rem_fc_40_120, bw_method=0.35)(g_40_120)
            k_2g_fc = gaussian_kde(pri_2g_40_120, bw_method=0.35)(g_40_120)
            k_rem_fc /= np.trapezoid(k_rem_fc, g_40_120)
            k_2g_fc /= np.trapezoid(k_2g_fc, g_40_120)
            bc_fc_40_120 = float(np.trapezoid(np.sqrt(k_rem_fc * k_2g_fc), g_40_120))
            ks_fc_d, ks_fc_p = ks_2samp(rem_fc_40_120, pri_2g_40_120)

            # (b) Zero-tuning empirical 95th-percentile m2 ceiling P95(m2) in every frame on [40, 120] M_sun
            m2_p95_ceil = float(np.percentile(m2_f, 95))
            idx_1g_p95 = mask_1g_spin & (m1_f <= m2_p95_ceil)
            rem_1g_p95_all = 0.95 * (m1_f[idx_1g_p95] + m2_f[idx_1g_p95])
            rem_p95_40_120 = rem_1g_p95_all[(rem_1g_p95_all >= 40.0) & (rem_1g_p95_all <= 120.0)]
            k_rem_p95 = gaussian_kde(rem_p95_40_120, bw_method=0.35)(g_40_120)
            k_rem_p95 /= np.trapezoid(k_rem_p95, g_40_120)
            bc_p95_40_120 = float(np.trapezoid(np.sqrt(k_rem_p95 * k_2g_fc), g_40_120))
            ks_p95_d, ks_p95_p = ks_2samp(rem_p95_40_120, pri_2g_40_120)

            # (c) Uniform <65 M_sun ceiling on [40, 130] M_sun (both distributions restricted to [40, 130] M_sun)
            idx_1g_sub = mask_1g_spin & (m1_f < 65.0)
            rem_1g_sub = 0.95 * (m1_f[idx_1g_sub] + m2_f[idx_1g_sub])
            rem_ge40 = rem_1g_sub[(rem_1g_sub >= 40.0) & (rem_1g_sub <= 130.0)]
            pri_2g_pisn = m1_f[mask_2g_spin & (m1_f >= 40.0) & (m1_f <= 130.0)]
            g_pisn = np.linspace(40.0, 130.0, 1000)
            k_rem_p = gaussian_kde(rem_ge40, bw_method=0.35)(g_pisn)
            k_2g_p = gaussian_kde(pri_2g_pisn, bw_method=0.35)(g_pisn)
            k_rem_p /= np.trapezoid(k_rem_p, g_pisn)
            k_2g_p /= np.trapezoid(k_2g_p, g_pisn)
            bc_pisn = float(np.trapezoid(np.sqrt(k_rem_p * k_2g_p), g_pisn))
            ks_d, ks_p = ks_2samp(rem_ge40, pri_2g_pisn)
            n_2g_w = int(np.sum(mask_2g_spin & (m1_f >= 40.0) & (m1_f <= 120.0)))
            n_rem_w = int(np.sum((rem_1g_sub >= 40.0) & (rem_1g_sub <= 120.0)))
            li_2026_inheritance["by_frame"][f_lbl] = {
                "full_catalog_bhattacharyya_bc": bc_all,
                "full_catalog_log_mass_bhattacharyya_bc": bc_all_log,
                "full_catalog_ks_D": float(ks_all_d),
                "full_catalog_ks_p": float(ks_all_p),
                "full_catalog_mannwhitney_p": float(mw_all_p),
                "median_M_rem_1G_all": float(np.median(rem_1g_all)),
                "median_m1_2G_all": float(np.median(pri_2g_all)),
                "ratio_m1_2G_to_M_rem_1G_all": float(np.median(pri_2g_all) / np.median(rem_1g_all)),
                "frame_consistent_pisn_40_120_bc": bc_fc_40_120,
                "frame_consistent_pisn_40_120_ks_D": float(ks_fc_d),
                "frame_consistent_pisn_40_120_ks_p": float(ks_fc_p),
                "frame_consistent_median_M_rem_1G_40_120": float(np.median(rem_fc_40_120)),
                "frame_consistent_median_m1_2G_40_120": float(np.median(pri_2g_40_120)),
                "p95_m2_ceiling_Msun": m2_p95_ceil,
                "p95_m2_ceiling_40_120_bc": bc_p95_40_120,
                "p95_m2_ceiling_40_120_ks_D": float(ks_p95_d),
                "p95_m2_ceiling_40_120_ks_p": float(ks_p95_p),
                "pisn_window_bhattacharyya_bc": bc_pisn,
                "pisn_window_ks_D_ge40": float(ks_d),
                "pisn_window_ks_p_ge40": float(ks_p),
                "median_M_rem_1G_ge40": float(np.median(rem_ge40)),
                "median_m1_2G_pisn_40_130": float(np.median(pri_2g_pisn)),
                "remnant_to_2g_scaling_ratio_fs_40_120": float(n_2g_w / max(n_rem_w, 1)),
            }

        # Alvarez-Lopez et al. (2026, arXiv:2606.12205) non-bulk spin asymmetry & cluster/AGN partition
        alvarez_lopez_asymmetry = {}
        for thr_c in (0.10, 0.15, 0.20):
            pos_m = all_chi >= thr_c
            neg_m = all_chi <= -thr_c
            n_p = int(np.sum(pos_m))
            n_n = int(np.sum(neg_m))
            n_tot_nb = n_p + n_n
            alvarez_lopez_asymmetry[f"abs_chi_ge_{thr_c:.2f}"] = {
                "n_non_bulk": n_tot_nb,
                "frac_non_bulk_of_catalog": float(n_tot_nb / len(all_chi)),
                "n_positive_aligned": n_p,
                "n_negative_antialigned": n_n,
                "pos_to_neg_ratio": float(n_p / max(n_n, 1)),
                "inferred_isotropic_cluster_fraction_of_non_bulk": float(2.0 * n_n / max(n_tot_nb, 1)),
                "inferred_aligned_agn_disk_fraction_of_non_bulk": float((n_p - n_n) / max(n_tot_nb, 1)),
                "negative_antialigned_median_m1_GR_Msun": float(np.median(all_m1_gr[neg_m])),
                "negative_antialigned_frac_ge65_GR": float(np.mean(all_m1_gr[neg_m] >= 65.0)),
                "negative_antialigned_median_m1_TEP_eps025_Msun": float(np.median(m1_t_eps025[neg_m])),
                "negative_antialigned_frac_ge65_TEP_eps025": float(np.mean(m1_t_eps025[neg_m] >= 65.0)),
            }

        # Nested temporal-well escape velocity & GW recoil retention (Paper 0 §7, Paper 6 two-branch sector)
        G_si, M_sun_si, pc_si, c_si, a_eff_si = 6.67430e-11, 1.98847e30, 3.085677581e16, 2.99792458e8, 1.20e-10
        def _maxwell_cdf(v_esc_kms, sig_1d_kms):
            x = v_esc_kms / (np.sqrt(2.0) * sig_1d_kms)
            return float(erf(x) - np.sqrt(2.0 / np.pi) * (v_esc_kms / sig_1d_kms) * np.exp(-x * x))

        nested_well_retention = {}
        for env_key, M_cl_s, a_cl_p, M_gal_s, a_gal_kp, r_max_kp, M_200_s, c_200, r_200_kp in [
            ("dwarf_host_NSC", 1.0e6, 2.0, 1.0e8, 0.4, 15.0, 1.0e10, 12.0, 45.0),
            ("field_spiral_NSC", 5.0e6, 2.5, 1.0e10, 2.0, 80.0, 3.0e11, 10.0, 140.0),
            ("massive_host_AGN_core_NSC", 2.0e7, 3.0, 5.0e10, 3.5, 150.0, 1.5e12, 8.5, 240.0),
        ]:
            Phi_N_c = G_si * (M_cl_s * M_sun_si) / (a_cl_p * pc_si)
            Phi_N_g = G_si * (M_gal_s * M_sun_si) / (a_gal_kp * 1e3 * pc_si)
            v_esc_N_baryon = float(np.sqrt(2.0 * (Phi_N_c + Phi_N_g)) / 1e3)
            r_s_kp = r_200_kp / c_200
            f_c_nfw = np.log(1.0 + c_200) - c_200 / (1.0 + c_200)
            x_m_nfw = r_max_kp / r_s_kp
            dPhi_nfw = float((G_si * M_200_s * M_sun_si / (r_s_kp * 1e3 * pc_si * f_c_nfw)) * (1.0 - np.log(1.0 + x_m_nfw) / x_m_nfw))
            v_esc_gr_nfw = float(np.sqrt(2.0 * (Phi_N_c + Phi_N_g + dPhi_nfw)) / 1e3)
            r1g_nfw, r2g_nfw = _maxwell_cdf(v_esc_gr_nfw, 120.0), _maxwell_cdf(v_esc_gr_nfw, 220.0)
            r_g = np.geomspace(0.1 * pc_si, r_max_kp * 1e3 * pc_si, 6000)
            g_N_t = (G_si * M_cl_s * M_sun_si * r_g / ((r_g ** 2 + (a_cl_p * pc_si) ** 2) ** 1.5)
                     + G_si * M_gal_s * M_sun_si * r_g / ((r_g ** 2 + (a_gal_kp * 1e3 * pc_si) ** 2) ** 1.5))
            # Exact two-branch screened acceleration a_phi = sqrt((g_N/2)^2 + g_N*a_eff) - g_N/2 (Paper 0 §7, Paper 6)
            a_phi_2branch = np.sqrt((0.5 * g_N_t) ** 2 + g_N_t * a_eff_si) - 0.5 * g_N_t
            dPhi_phi_2branch = float(np.trapezoid(a_phi_2branch, r_g))
            v_esc_tep_2branch = float(np.sqrt(2.0 * (Phi_N_c + Phi_N_g + dPhi_phi_2branch)) / 1e3)
            # Deep low-acceleration asymptotic limit sqrt(g_N * a_eff) for reference
            dPhi_phi = float(np.trapezoid(np.sqrt(g_N_t * a_eff_si), r_g))
            v_esc_tep = float(np.sqrt(2.0 * (Phi_N_c + Phi_N_g + dPhi_phi)) / 1e3)
            u_grav_loc = float((Phi_N_c + Phi_N_g + dPhi_phi_2branch) / (c_si ** 2))
            r1g_n, r1g_t = _maxwell_cdf(v_esc_N_baryon, 120.0), _maxwell_cdf(v_esc_tep, 120.0)
            r2g_n, r2g_t = _maxwell_cdf(v_esc_N_baryon, 220.0), _maxwell_cdf(v_esc_tep, 220.0)
            r1g_t_2b, r2g_t_2b = _maxwell_cdf(v_esc_tep_2branch, 120.0), _maxwell_cdf(v_esc_tep_2branch, 220.0)
            rmax_sens = {}
            for mult_r in (0.5, 1.0, 2.0):
                r_g_m = np.geomspace(0.1 * pc_si, mult_r * r_max_kp * 1e3 * pc_si, 6000)
                g_N_m = (G_si * M_cl_s * M_sun_si * r_g_m / ((r_g_m ** 2 + (a_cl_p * pc_si) ** 2) ** 1.5)
                         + G_si * M_gal_s * M_sun_si * r_g_m / ((r_g_m ** 2 + (a_gal_kp * 1e3 * pc_si) ** 2) ** 1.5))
                a_2b_m = np.sqrt((0.5 * g_N_m) ** 2 + g_N_m * a_eff_si) - 0.5 * g_N_m
                v_2b_m = float(np.sqrt(2.0 * (Phi_N_c + Phi_N_g + float(np.trapezoid(a_2b_m, r_g_m)))) / 1e3)
                rmax_sens[f"r_max_{mult_r:g}x_{mult_r * r_max_kp:g}_kpc"] = {
                    "v_esc_nested_TEP_2branch_kms": v_2b_m,
                    "ret_1G_1G_sig120": _maxwell_cdf(v_2b_m, 120.0),
                    "ret_2G_2G_sig220": _maxwell_cdf(v_2b_m, 220.0),
                }
            nested_well_retention[env_key] = {
                "baryonic_profile": "Concentric Plummer spheres: cluster (M_cl, a_cl) + host galaxy (M_gal, a_gal); 3D Maxwellian GW-recoil kicks (sigma_1D = 120 km/s for 1G+1G, 220 km/s for 2G+2G)",
                "M_cl_Msun": M_cl_s,
                "a_cl_pc": a_cl_p,
                "M_gal_Msun": M_gal_s,
                "a_gal_kpc": a_gal_kp,
                "r_min_pc": 0.1,
                "r_max_kpc": r_max_kp,
                "v_esc_baryon_GR_kms": v_esc_N_baryon,
                "v_esc_GR_plus_NFW_halo_kms": v_esc_gr_nfw,
                "v_esc_nested_TEP_2branch_screened_kms": v_esc_tep_2branch,
                "v_esc_nested_TEP_kms": v_esc_tep,
                "local_clock_depression_1_minus_A_loc": u_grav_loc,
                "ret_1G_1G_sig120_baryon_GR": r1g_n,
                "ret_1G_1G_sig120_GR_plus_NFW_halo": r1g_nfw,
                "ret_1G_1G_sig120_nested_TEP_2branch": r1g_t_2b,
                "ret_1G_1G_boost_factor_2branch": float(r1g_t_2b / max(r1g_n, 1e-6)),
                "ret_1G_1G_sig120_nested_TEP": r1g_t,
                "ret_1G_1G_boost_factor": float(r1g_t / max(r1g_n, 1e-6)),
                "ret_2G_2G_sig220_baryon_GR": r2g_n,
                "ret_2G_2G_sig220_GR_plus_NFW_halo": r2g_nfw,
                "ret_2G_2G_sig220_nested_TEP_2branch": r2g_t_2b,
                "ret_2G_2G_boost_factor_2branch": float(r2g_t_2b / max(r2g_n, 1e-6)),
                "ret_2G_2G_sig220_nested_TEP": r2g_t,
                "ret_2G_2G_boost_factor": float(r2g_t / max(r2g_n, 1e-6)),
                "outer_boundary_r_max_sensitivity": rmax_sens,
            }

        gw231123_diag = {}
        if gw231123_rec:
            m1_23, m2_23, dl_23 = float(gw231123_rec["mass_1_source"]), float(gw231123_rec["mass_2_source"]), float(gw231123_rec["luminosity_distance"])
            zL_23 = float(gw231123_rec.get("redshift") or _z_of_d(dl_23))
            zT_23 = float(_z_true_of_d(dl_23))
            m1_det_23, m2_det_23 = m1_23 * (1.0 + zL_23), m2_23 * (1.0 + zL_23)
            gw231123_diag = {
                "event_name": "GW231123_135430",
                "d_L_GW_Mpc": dl_23,
                "z_L": zL_23,
                "z_T": zT_23,
                "m1_GR_Msun": m1_23,
                "m2_GR_Msun": m2_23,
                "m1_det_Msun": m1_det_23,
                "m2_det_Msun": m2_det_23,
                "m1_TEP_eps025_Msun": float(m1_det_23 * ((1.0 + zT_23) ** 0.25)),
                "m2_TEP_eps025_Msun": float(m2_det_23 * ((1.0 + zT_23) ** 0.25)),
                "m1_TEP_eps033_Msun": float(m1_det_23),
                "m2_TEP_eps033_Msun": float(m2_det_23),
                "m1_TEP_eps0_Msun": float(m1_det_23 * (1.0 + zT_23)),
                "m2_TEP_eps0_Msun": float(m2_det_23 * (1.0 + zT_23)),
            }

        # Held-out O4 (GW23-GW25, N=182; precision-matched N=110) and O4b (GW24-GW25, N=101)
        # event-by-event spin-dispersion test (zero use of aggregate f_2G = f_gap!):
        from scipy.stats import levene
        is_o4_ev = np.array([
            any(str(ev.get("commonName") or ev.get("event_key") or "").startswith(p) for p in ("GW23", "GW24", "GW25"))
            for ev in chi_data
            if (ev.get("redshift") or _z_of_d(float(ev["luminosity_distance"]))) is not None
        ], dtype=bool)
        is_o4b_ev = np.array([
            any(str(ev.get("commonName") or ev.get("event_key") or "").startswith(p) for p in ("GW24", "GW25"))
            for ev in chi_data
            if (ev.get("redshift") or _z_of_d(float(ev["luminosity_distance"]))) is not None
        ], dtype=bool)
        tr_o13_m = ~is_o4_ev
        te_o4_hp_m = is_o4_ev & hp_mask

        def _score_o4_event_disp(ep_val):
            m1_f = all_m1_gr if ep_val is None else all_m1_gr * (1.0 + all_zL) * ((1.0 + all_zT) ** (1.0 - 3.0 * ep_val))
            gap_tr = m1_f[tr_o13_m] >= 65.0
            gap_te = m1_f[te_o4_hp_m] >= 65.0
            c_tr, c_te = all_chi[tr_o13_m], all_chi[te_o4_hp_m]
            mu_sub = float(np.mean(c_tr[~gap_tr]))
            s_sub = float(np.std(c_tr[~gap_tr], ddof=1))
            s_gap = float(np.std(c_tr[gap_tr], ddof=1)) if np.sum(gap_tr) >= 3 else s_sub
            s_v = np.where(gap_te, s_gap, s_sub)
            mu_v = np.where(gap_te, 0.0, mu_sub)
            ll_te = float(np.sum(-0.5 * ((c_te - mu_v) / s_v) ** 2 - np.log(np.sqrt(2.0 * np.pi) * s_v)))
            lev_f, lev_p = levene(c_te[gap_te], c_te[~gap_te]) if np.sum(gap_te) >= 3 else (0.0, 1.0)
            mw_abs_p = float(mannwhitneyu(np.abs(c_te[gap_te]), np.abs(c_te[~gap_te]), alternative="greater").pvalue) if np.sum(gap_te) >= 3 else 1.0
            mw_p2g_p = float(mannwhitneyu(post_2g_all[te_o4_hp_m][gap_te], post_2g_all[te_o4_hp_m][~gap_te], alternative="greater").pvalue) if np.sum(gap_te) >= 3 else 1.0
            gap_o4b = m1_f[is_o4b_ev] >= 65.0
            mw_o4b_p2g = float(mannwhitneyu(post_2g_all[is_o4b_ev][gap_o4b], post_2g_all[is_o4b_ev][~gap_o4b], alternative="greater").pvalue) if np.sum(gap_o4b) >= 3 else 1.0
            return {
                "ll_o4_hp_event_dispersion": ll_te,
                "sigma_sub_trained_o1_o3": s_sub,
                "sigma_gap_trained_o1_o3": s_gap,
                "n_gap_o4_hp": int(np.sum(gap_te)),
                "levene_F_o4_hp": float(lev_f),
                "levene_p_o4_hp": float(lev_p),
                "mannwhitney_abs_chi_o4_hp_p": mw_abs_p,
                "mannwhitney_P2G_o4_hp_p": mw_p2g_p,
                "n_gap_o4b_all": int(np.sum(gap_o4b)),
                "mannwhitney_P2G_o4b_all_p": mw_o4b_p2g,
            }

        o4_disp_gr = _score_o4_event_disp(None)
        o4_disp_by_eps = {"GR": o4_disp_gr}
        for ep_d in (0.0, 0.20, 0.25, 0.30, 1.0 / 3.0):
            res_d = _score_o4_event_disp(ep_d)
            res_d["dll_vs_GR_o4_hp"] = float(res_d["ll_o4_hp_event_dispersion"] - o4_disp_gr["ll_o4_hp_event_dispersion"])
            o4_disp_by_eps[f"TEP_eps_{ep_d:.4f}".rstrip("0").rstrip(".")] = res_d

        # Lower GR primary-mass boundaries (42, 45, 50 M_sun), sample-size-matched redshift-only (z_L >= 0.500)
        # and detector-mass-only (m_{1,det} >= 58.7 M_sun) classifier controls, plus chi_eff measurement-error deconvolution:
        def _score_o4_classifier(g_tr_mask, g_te_mask):
            c_tr, c_te = all_chi[tr_o13_m], all_chi[te_o4_hp_m]
            s_tr_err, s_te_err = all_sig_chi[tr_o13_m], all_sig_chi[te_o4_hp_m]
            mu_sub = float(np.mean(c_tr[~g_tr_mask]))
            s_sub = float(np.std(c_tr[~g_tr_mask], ddof=1))
            s_gap = float(np.std(c_tr[g_tr_mask], ddof=1)) if np.sum(g_tr_mask) >= 3 else s_sub
            s_v = np.where(g_te_mask, s_gap, s_sub)
            mu_v = np.where(g_te_mask, 0.0, mu_sub)
            ll_pt = float(np.sum(-0.5 * ((c_te - mu_v) / s_v) ** 2 - np.log(np.sqrt(2.0 * np.pi) * s_v)))
            s_sub_int = float(np.sqrt(max(s_sub ** 2 - np.median(s_tr_err[~g_tr_mask] ** 2), 0.02 ** 2)))
            s_gap_int = float(np.sqrt(max(s_gap ** 2 - np.median(s_tr_err[g_tr_mask] ** 2), 0.02 ** 2))) if np.sum(g_tr_mask) >= 3 else s_sub_int
            s_tot_te = np.sqrt(np.where(g_te_mask, s_gap_int ** 2, s_sub_int ** 2) + s_te_err ** 2)
            ll_deconv = float(np.sum(-0.5 * ((c_te - mu_v) / s_tot_te) ** 2 - np.log(np.sqrt(2.0 * np.pi) * s_tot_te)))
            lev_f, lev_p = levene(c_te[g_te_mask], c_te[~g_te_mask]) if np.sum(g_te_mask) >= 3 else (0.0, 1.0)
            return {
                "n_tr_upper": int(np.sum(g_tr_mask)),
                "n_te_upper": int(np.sum(g_te_mask)),
                "ll_o4_hp_point": round(ll_pt, 2),
                "ll_o4_hp_error_deconvolved": round(ll_deconv, 2),
                "levene_F": round(float(lev_f), 3),
                "levene_p": round(float(lev_p), 5),
            }

        m1_det_all = all_m1_gr * (1.0 + all_zL)
        o4_classifier_and_deconvolution_controls = {
            "GR_m1_ge_42_Msun": _score_o4_classifier(all_m1_gr[tr_o13_m] >= 42.0, all_m1_gr[te_o4_hp_m] >= 42.0),
            "GR_m1_ge_45_Msun": _score_o4_classifier(all_m1_gr[tr_o13_m] >= 45.0, all_m1_gr[te_o4_hp_m] >= 45.0),
            "GR_m1_ge_50_Msun": _score_o4_classifier(all_m1_gr[tr_o13_m] >= 50.0, all_m1_gr[te_o4_hp_m] >= 50.0),
            "redshift_only_zL_ge_0p500_matched_n18": _score_o4_classifier(all_zL[tr_o13_m] >= 0.500, all_zL[te_o4_hp_m] >= 0.500),
            "detector_mass_only_m1det_ge_58p7_Msun_matched_n18": _score_o4_classifier(m1_det_all[tr_o13_m] >= 58.7, m1_det_all[te_o4_hp_m] >= 58.7),
            "TEP_eps_0p20_m1tilde_ge_65": _score_o4_classifier((m1_det_all * ((1.0 + all_zT) ** 0.40))[tr_o13_m] >= 65.0, (m1_det_all * ((1.0 + all_zT) ** 0.40))[te_o4_hp_m] >= 65.0),
            "TEP_eps_0p25_m1tilde_ge_65": _score_o4_classifier(m1_t_eps025[tr_o13_m] >= 65.0, m1_t_eps025[te_o4_hp_m] >= 65.0),
            "TEP_eps_0p30_m1tilde_ge_65": _score_o4_classifier((m1_det_all * ((1.0 + all_zT) ** 0.10))[tr_o13_m] >= 65.0, (m1_det_all * ((1.0 + all_zT) ** 0.10))[te_o4_hp_m] >= 65.0),
        }

        # Published GWOSC numerical-relativity final_mass_source check & 1-to-1 redshift-matched control on 1G-to-2G inheritance:
        mf_lookup = {}
        for eq_ev in comb_q_raw:
            en_c = eq_ev.get("event_name") or eq_ev.get("commonName")
            if en_c and eq_ev.get("final_mass_source"):
                mf_lookup[str(en_c)] = float(eq_ev["final_mass_source"])
                mf_lookup[str(en_c).split("-v")[0]] = float(eq_ev["final_mass_source"])
        all_mf_gr = np.array([
            float(ev.get("final_mass_source") or mf_lookup.get(ev.get("commonName") or "") or mf_lookup.get(str(ev.get("event_key") or "").split("-v")[0]) or (0.95 * (float(ev["mass_1_source"]) + float(ev.get("mass_2_source") or 0.7 * float(ev["mass_1_source"])))))
            for ev in chi_data
            if (ev.get("redshift") or _z_of_d(float(ev["luminosity_distance"]))) is not None
        ], dtype=float)
        ks_nr_gr_d, ks_nr_gr_p = ks_2samp(all_mf_gr[mask_1g_spin], all_m1_gr[mask_2g_spin])
        ks_nr_t25_d, ks_nr_t25_p = ks_2samp(all_mf_gr[mask_1g_spin] * sf_025_arr[mask_1g_spin], all_m1_gr[mask_2g_spin] * sf_025_arr[mask_2g_spin])
        rem_nr_t25_w = (all_mf_gr * sf_025_arr)[mask_1g_spin & ((all_m1_gr * sf_025_arr) < 65.0)]
        rem_nr_t25_w = rem_nr_t25_w[(rem_nr_t25_w >= 40.0) & (rem_nr_t25_w <= 120.0)]
        pri_nr_t25_w = (all_m1_gr * sf_025_arr)[mask_2g_spin & ((all_m1_gr * sf_025_arr) >= 40.0) & ((all_m1_gr * sf_025_arr) <= 120.0)]
        ks_nr_t25_w_d, ks_nr_t25_w_p = ks_2samp(rem_nr_t25_w, pri_nr_t25_w)
        li_2026_inheritance["published_gwosc_final_mass_source_nr_audit"] = {
            "GR_full_ks_D": round(float(ks_nr_gr_d), 4),
            "GR_full_ks_p": float(ks_nr_gr_p),
            "TEP_eps025_full_ks_D": round(float(ks_nr_t25_d), 4),
            "TEP_eps025_full_ks_p": round(float(ks_nr_t25_p), 4),
            "TEP_eps025_window_40_120_ks_D": round(float(ks_nr_t25_w_d), 4),
            "TEP_eps025_window_40_120_ks_p": round(float(ks_nr_t25_w_p), 4),
        }

        mixture_fits = {
            "model_components": "1G: N(0.05, 0.08^2); 2G+ isotropic: N(0.00, 0.25^2)",
            "held_out_o4_and_o4b_event_level_spin_dispersion_test": {
                "n_train_o1_o3": int(np.sum(tr_o13_m)),
                "n_test_o4_precision_matched": int(np.sum(te_o4_hp_m)),
                "n_test_o4b_all": int(np.sum(is_o4b_ev)),
                "by_model": o4_disp_by_eps,
                "classifier_and_error_deconvolution_controls": o4_classifier_and_deconvolution_controls,
            },
            "flanagan_2026_mass_ratio_q_transition": flanagan_q_transition,
            "li_2026_remnant_to_2g_spectral_inheritance": li_2026_inheritance,
            "alvarez_lopez_2026_non_bulk_spin_asymmetry": alvarez_lopez_asymmetry,
            "nested_temporal_well_recoil_retention": nested_well_retention,
            "gw231123_upper_gap_resolution": gw231123_diag,
            "gap_window_lower_edge_sensitivity": gap_window_sensitivity,
            "per_event_2g_posterior_responsibility_test": {
                "spearman_m1_tilde_eps0_vs_P2G": {"rho": float(rho_p2g_0), "p": float(p_p2g_0)},
                "spearman_m1_tilde_eps025_vs_P2G": {"rho": float(rho_p2g_025), "p": float(p_p2g_025)},
                "mannwhitney_P2G_gap_vs_subgap_eps025_p": float(mw_p2g_025.pvalue),
                "mannwhitney_P2G_ge65_vs_lt65_eps0_p": float(mw_p2g_0.pvalue),
            },
            "z_L_le_0p3": _fit_2g_mixture(all_chi[all_zL <= 0.3]),
            "z_L_gt_0p3": _fit_2g_mixture(all_chi[all_zL > 0.3]),
            "m1_tilde_lt_65": _fit_2g_mixture(all_chi[all_m1t < 65.0]),
            "m1_tilde_ge_65": _fit_2g_mixture(all_chi[all_m1t >= 65.0]),
            "z_L_gt_0p3_and_m1_tilde_ge_65": _fit_2g_mixture(all_chi[(all_zL > 0.3) & (all_m1t >= 65.0)]),
            "eps_spin_gap_likelihood_profile": eps_spin_profile,
            "gr_cluster_synthesis_reference_range": [0.10, 0.20],
            "matched_n172_high_z_gap_occupation": {
                "n_high_z": int(hi_z_mask.sum()),
                "tep_eps0_in_65_130": float(np.mean((all_m1t[hi_z_mask] >= 65.0) & (all_m1t[hi_z_mask] <= 130.0))),
                "tep_eps0_ge_65": float(np.mean(all_m1t[hi_z_mask] >= 65.0)),
                "tep_eps025_in_65_130": float(np.mean((m1_t_eps025[hi_z_mask] >= 65.0) & (m1_t_eps025[hi_z_mask] <= 130.0))),
                "tep_eps033_in_65_130": float(np.mean((m1_t_eps033[hi_z_mask] >= 65.0) & (m1_t_eps033[hi_z_mask] <= 130.0))),
                "gr_in_65_130": float(np.mean((all_m1_gr[hi_z_mask] >= 65.0) & (all_m1_gr[hi_z_mask] <= 130.0))),
                "gr_ge_65": float(np.mean(all_m1_gr[hi_z_mask] >= 65.0)),
            },
            "gr_pisn_gap_occupation_n276": {
                "frac_m1_gr_in_pisn_gap_65_130_all": float(np.mean((all_m1_gr >= 65.0) & (all_m1_gr <= 130.0))),
                "n_m1_gr_in_pisn_gap_65_130_all": int(np.sum((all_m1_gr >= 65.0) & (all_m1_gr <= 130.0))),
                "frac_m1_gr_in_pisn_gap_65_130_zL_gt_0p3": float(np.mean((all_m1_gr[all_zL > 0.3] >= 65.0) & (all_m1_gr[all_zL > 0.3] <= 130.0))),
                "n_m1_gr_in_pisn_gap_65_130_zL_gt_0p3": int(np.sum((all_m1_gr[all_zL > 0.3] >= 65.0) & (all_m1_gr[all_zL > 0.3] <= 130.0))),
                "frac_m1_gr_ge_65_zL_gt_0p3": float(np.mean(all_m1_gr[all_zL > 0.3] >= 65.0)),
            },
            "precision_matched_low_sigma_chi_control": {
                "median_1sigma_chi_eff_uncertainty": med_sig_chi,
                "n_high_precision": int(hp_mask.sum()),
                "z_L_le_0p3": _fit_2g_mixture(all_chi[hp_mask & (all_zL <= 0.3)]),
                "z_L_gt_0p3": _fit_2g_mixture(all_chi[hp_mask & (all_zL > 0.3)]),
                "m1_tilde_lt_65": _fit_2g_mixture(all_chi[hp_mask & (all_m1t < 65.0)]),
                "m1_tilde_ge_65": _fit_2g_mixture(all_chi[hp_mask & (all_m1t >= 65.0)]),
                "matched_n54_high_z_gap_occupation": {
                    "n_high_z_hp": int(hi_hp_mask.sum()),
                    "tep_eps0_in_65_130": float(np.mean((all_m1t[hi_hp_mask] >= 65.0) & (all_m1t[hi_hp_mask] <= 130.0))),
                    "tep_eps025_in_65_130": float(np.mean((m1_t_eps025[hi_hp_mask] >= 65.0) & (m1_t_eps025[hi_hp_mask] <= 130.0))),
                    "tep_eps033_in_65_130": float(np.mean((m1_t_eps033[hi_hp_mask] >= 65.0) & (m1_t_eps033[hi_hp_mask] <= 130.0))),
                    "gr_in_65_130": float(np.mean((all_m1_gr[hi_hp_mask] >= 65.0) & (all_m1_gr[hi_hp_mask] <= 130.0))),
                },
            },
        }
        matched_m1t, matched_eabs = [], []
        for r in rows:
            en = r["event_name"]
            base = en.split("-v")[0]
            c_rec = chi_lookup.get(en) or chi_lookup.get(base)
            if c_rec is not None and r["mass_1_matter_canonical"] is not None:
                cv, clo, cup = c_rec
                sig_c = 0.5 * (abs(clo) + abs(cup))
                e_abs = (sig_c * np.sqrt(2.0 / np.pi) * np.exp(-cv ** 2 / (2.0 * sig_c ** 2))
                         + abs(cv) * float(erf(abs(cv) / (sig_c * np.sqrt(2.0))))) if sig_c > 0 else abs(cv)
                matched_m1t.append(float(r["mass_1_matter_canonical"]))
                matched_eabs.append(float(e_abs))
        matched_m1t = np.array(matched_m1t, dtype=float)
        matched_eabs = np.array(matched_eabs, dtype=float)
        rho_42, p_42 = spearmanr(matched_m1t, matched_eabs)
        mw_42 = mannwhitneyu(matched_eabs[matched_m1t >= 65.0], matched_eabs[matched_m1t < 65.0], alternative="greater")
        spin_test = {
            "n_gwosc_unique_bbh": int(len(all_m1t)),
            "spearman_m1_tilde_vs_abs_chi_eff": {"rho": float(rho_m1_achi), "p": float(p_m1_achi)},
            "spearman_z_true_vs_abs_chi_eff": {"rho": float(rho_zT_achi), "p": float(p_zT_achi)},
            "spearman_m1_tilde_vs_signed_chi_eff": {"rho": float(rho_m1_chi_signed), "p": float(p_m1_chi_signed)},
            "levene_variance_test_m1_ge_65_vs_lt_65": {"F": float(lev_stat), "p": float(lev_p)},
            "below_65_M_sun": {
                "n": int((all_m1t < 65.0).sum()),
                "rms_chi_eff": float(np.sqrt(np.mean(all_chi[all_m1t < 65.0] ** 2))),
                "mean_abs_chi_eff": float(np.mean(all_achi[all_m1t < 65.0])),
                "frac_abs_chi_gt_0p20": float(np.mean(all_achi[all_m1t < 65.0] > 0.20)),
                "frac_chi_lt_minus_0p05_antialigned": float(np.mean(all_chi[all_m1t < 65.0] < -0.05)),
            },
            "in_or_above_pisn_gap_ge_65_M_sun": {
                "n": int((all_m1t >= 65.0).sum()),
                "rms_chi_eff": float(np.sqrt(np.mean(all_chi[all_m1t >= 65.0] ** 2))),
                "mean_abs_chi_eff": float(np.mean(all_achi[all_m1t >= 65.0])),
                "frac_abs_chi_gt_0p20": float(np.mean(all_achi[all_m1t >= 65.0] > 0.20)),
                "frac_chi_lt_minus_0p05_antialigned": float(np.mean(all_chi[all_m1t >= 65.0] < -0.05)),
            },
            "step09m_matched_subset_posterior_expected_abs_chi": {
                "n_matched": int(len(matched_m1t)),
                "spearman_m1_tilde_vs_E_abs_chi_eff": {"rho": float(rho_42), "p": float(p_42)},
                "mannwhitney_ge65_vs_lt65_p": float(mw_42.pvalue),
            },
            "two_component_1g_2g_spin_mixture": mixture_fits,
        }
    pisn_diagnostics["hierarchical_spin_test"] = spin_test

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
        "pair_instability_gap_diagnostics": pisn_diagnostics,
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
