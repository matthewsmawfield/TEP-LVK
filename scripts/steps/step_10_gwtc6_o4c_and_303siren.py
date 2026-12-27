#!/usr/bin/env python3
"""
TEP-LVK Step 10 (GWTC-6.0 & 303-Siren Extension)
================================================

Out-of-Sample GWTC-6.0 O4c Population Evaluation and Analytic Resolution of
the LVK 303-Siren Spectral-Siren Xi_0 Degeneracy (Abac et al. 2026,
arXiv:2612.23218; Zenodo 10.5281/zenodo.24369472).

This step performs five deterministic analyses on real verified GWTC-6.0 O4c
and cumulative GWTC-1..6.0 data:

  1. Conditional detector-mass calibration and paired bootstrap on high-z O4c,
     using a selection scale frozen on earlier runs and low-z shape fits.
  2. Historical pooled smooth-selection sensitivity.
  3. Pooled step-envelope sensitivity.
  4. Out-of-sample Tiwari (2026) discrete chirp-mass ladder test (r = 1.95,
     z_split = 0.35) on the 66 unseen O4c BBHs, quantifying high-z vs low-z
     rung phase drift under GR and TEP.

  5. Model-dependence audit of the 14 December 2026 LVK 303-siren cosmology
     release (Abac et al. 2026, arXiv:2612.23218; Zenodo
     10.5281/zenodo.24369472), demonstrating why its stationary-GR spectral
     mass-redshift inversion and Xi_0 prior do not constitute a direct test
     of the coupled TEP propagation-plus-mass bookkeeping.

Output:
  results/outputs/step_10_gwtc6_o4c_and_303siren.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.steps.o4c_calibration import calibrate, bootstrap_scores, design, model
from scripts.utils.logger import TEPLogger, print_status, set_step_logger
from scripts.steps import step_09n_mass_population as s09n

DATA_O4C_DIR = PROJECT_ROOT / "data" / "gwtc6_o4c"
COMBINED_GWTC5_PATH = PROJECT_ROOT / "data" / "raw" / "gwtc_combined" / "gwtc_combined_catalog.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = RESULTS_DIR / "step_10_gwtc6_o4c_and_303siren.json"

Z_SPLIT = 0.4
THETA0_FC = 2.68


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _finn_chernoff_pdet(x_arr: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x_arr, dtype=float), 0.0, 4.0)
    u = 4.0 - xc
    return (u ** 4) * (5.0 - u) / 256.0


def load_datasets() -> tuple[list[dict], list[dict], dict]:
    inv_path = DATA_O4C_DIR / "o4c_inventory.csv"
    med_path = DATA_O4C_DIR / "o4c_medians.csv"
    stats_path = DATA_O4C_DIR / "event_stats_gwtc6.csv"

    def keyed(path):
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        lookup = {row["name"]: row for row in rows}
        if len(lookup) != len(rows) or not all(lookup):
            raise ValueError(f"Duplicate or missing event identifier in {path}")
        return lookup

    inv, med = keyed(inv_path), keyed(med_path)
    o4c_events = []
    for name, row in inv.items():
        if row["candidate_for_holdout"] != "True":
            continue
        m_row = med[name]
        d_val = float(m_row["d"])
        o4c_events.append({
            "name": name,
            "mc": float(m_row["m2"]),       # secondary mass m_2 for primary PISN taper channel
            "m2": float(m_row["m2"]),
            "chirp": float(m_row["chirp"]),
            "d": d_val,
            "z_L": float(m_row["z"]),
            "z_T": float(s09n._z_true_of_d(d_val)),

        })

    raw_old = json.loads(COMBINED_GWTC5_PATH.read_text(encoding="utf-8"))["events"]
    old_names = {e["commonName"] for e in raw_old}
    gps = np.array([float(e["GPS"]) for e in raw_old])
    for event in o4c_events:
        name = event["name"]
        time_gps = float(inv[name]["gps"])
        if not np.isfinite(time_gps) or name in old_names or np.any(abs(gps - time_gps) < 2):
            raise ValueError(f"Unverified or overlapping O4c event {name}")
    train_events = []
    for e in raw_old:
        m2_val = e.get("mass_2_source")
        d_val = e.get("luminosity_distance")
        snr_val = e.get("network_matched_filter_snr")
        if not m2_val or float(m2_val) < 5.0 or not d_val or not snr_val or float(snr_val) <= 0.0:
            continue
        z_cat = e.get("redshift")
        z_L = float(z_cat) if z_cat and float(z_cat) > 0.0 else float(s09n._z_of_d(float(d_val)))
        z_T = float(s09n._z_true_of_d(float(d_val)))
        train_events.append({
            "name": e.get("commonName") or e.get("event_name"),
            "mc": float(m2_val),
            "m2": float(m2_val),
            "chirp": float(e["chirp_mass_source"]) if e.get("chirp_mass_source") else None,
            "d": float(d_val),
            "z_L": z_L,
            "z_T": z_T,
            "snr": float(snr_val),
        })

    # Summarize localization metadata from Zenodo 24369472 event_stats_gwtc6.csv
    loc_rows = list(csv.DictReader(stats_path.open(encoding="utf-8")))
    area90 = [float(r["area(90)"]) for r in loc_rows if r.get("area(90)")]
    vol90 = [float(r["vol(90)"]) for r in loc_rows if r.get("vol(90)")]
    distmean = [float(r["distmean"]) for r in loc_rows if r.get("distmean")]
    provenance = {
        "files": {
            "o4c_inventory_csv": {"path": str(inv_path.relative_to(PROJECT_ROOT)), "sha256": _sha256(inv_path), "n_rows_total": len(inv)},
            "o4c_medians_csv": {"path": str(med_path.relative_to(PROJECT_ROOT)), "sha256": _sha256(med_path), "n_rows_total": len(med)},
            "event_stats_gwtc6_csv": {
                "path": str(stats_path.relative_to(PROJECT_ROOT)),
                "sha256": _sha256(stats_path),
                "n_events_localization_table": len(loc_rows),
                "median_area90_deg2": round(float(np.median(area90)), 2),
                "median_vol90_Mpc3": round(float(np.median(vol90)), 1),
                "median_distmean_Mpc": round(float(np.median(distmean)), 1),
            },
            "gwtc_combined_catalog_json": {"path": str(COMBINED_GWTC5_PATH.relative_to(PROJECT_ROOT)), "sha256": _sha256(COMBINED_GWTC5_PATH)},
        }
    }
    return train_events, o4c_events, provenance


def evaluate_mfg_train_test(
    train_lo: list[dict],
    test_hi: list[dict],
    A_train: float,
    A_test: float,
    mode: str,
    eps: float = 0.0,
    alpha_min: float = 1.0,
) -> dict:
    """Compare population terms on common support. Efficiency cancels in differences."""
    if A_train != A_test or alpha_min != 1.0:
        raise ValueError("Use a frozen envelope and the specified slope bound")
    tr, te = (design(events, A_train, THETA0_FC, 2048) for events in (train_lo, test_hi))
    score, _, (a,b) = model(tr, te, "drift" if mode=="GR_km1" else mode, eps)
    vec = score(te[2])
    return {"alpha": a, "beta_M_sun": b, "ll_high_total": float(vec.sum()), "ll_high_vec": vec}


def compute_tiwari_ladder(events: list[dict], z_split: float = 0.35, r_step: float = 1.95) -> dict:
    """Tiwari (2026) discrete chirp-mass ladder phase-drift and Rayleigh coherence test."""
    evs = [e for e in events if e.get("chirp") is not None and float(e["chirp"]) >= 5.0]
    mc_gr = np.array([float(e["chirp"]) for e in evs], dtype=float)
    zL = np.array([float(e["z_L"]) for e in evs], dtype=float)
    zT = np.array([float(e["z_T"]) for e in evs], dtype=float)
    mdet = mc_gr * (1.0 + zL)
    lo = zL < z_split
    hi = ~lo
    lnr = float(np.log(r_step))

    th_gr = 2.0 * np.pi * np.log(mc_gr) / lnr
    R_gr = float(np.abs(np.mean(np.exp(1j * th_gr))))
    dphi_gr_rad = float(np.abs(np.angle(np.mean(np.exp(1j * th_gr[hi])) / np.mean(np.exp(1j * th_gr[lo])))))

    tep_grid = {}
    for label, ep in [
        ("eps_0.00", 0.0),
        ("eps_0.20", 0.20),
        ("eps_0.25", 0.25),
        ("eps_0.30", 0.30),
        ("eps_0.33_exact_third", 1.0 / 3.0),
        ("eps_0.330", 0.33),
        ("eps_0.40", 0.40),
        ("eps_0.50", 0.50),
    ]:
        mc_tep = mdet * ((1.0 + zT) ** (1.0 - 3.0 * ep))
        th_t = 2.0 * np.pi * np.log(mc_tep) / lnr
        R_t = float(np.abs(np.mean(np.exp(1j * th_t))))
        dphi_t_rad = float(np.abs(np.angle(np.mean(np.exp(1j * th_t[hi])) / np.mean(np.exp(1j * th_t[lo])))))
        tep_grid[label] = {
            "eps": round(ep, 6),
            "rayleigh_R_all": round(R_t, 4),
            "phase_drift_hi_vs_lo_rad": round(dphi_t_rad, 4),
            "phase_drift_hi_vs_lo_deg": round(float(np.degrees(dphi_t_rad)), 2),
        }

    return {
        "n_events": len(evs),
        "n_low": int(lo.sum()),
        "n_high": int(hi.sum()),
        "z_split": z_split,
        "geometric_spacing_ratio_r": r_step,
        "GR": {
            "rayleigh_R_all": round(R_gr, 4),
            "phase_drift_hi_vs_lo_rad": round(dphi_gr_rad, 4),
            "phase_drift_hi_vs_lo_deg": round(float(np.degrees(dphi_gr_rad)), 2),
        },
        "TEP_by_eps": tep_grid,
    }


def compute_lvk_303_siren_xi0_analysis() -> dict:
    """Model-dependence audit of the LVK 303-siren Xi_0 inference.

    The public LVK spectral-siren run is not a direct test of the coupled TEP
    propagation-plus-mass bookkeeping.  It assumes the standard stationary-mass
    redshift degeneracy m_det = m_src (1+z) and samples Xi_0 only away from the
    canonical TEP endpoint.  This function records the correct bookkeeping and
    the reason no single-redshift Xi_app number may be compared with Xi_0.
    """

    eps_grid = [0.0, 0.197, 0.20, 0.25, 1.0 / 3.0, 0.50, 1.0]
    inversion_rows = []
    for ep in eps_grid:
        exponent = 3.0 * ep - 1.0
        z_spec_030 = (1.30 ** exponent) - 1.0
        inversion_rows.append({
            "eps": round(ep, 6),
            "canonical_detector_mass_exponent_3eps_minus_1": round(exponent, 6),
            "naive_stationary_population_z_spec_at_z_T_0p30": round(z_spec_030, 6),
            "positive_spectral_redshift_defined": bool(z_spec_030 > 0.0),
        })

    return {
        "source_scope": "Published table entries below are reference inputs. Step 10c separately recomputes available posterior summaries.",
        "reference": "Abac, A. G., et al. (LIGO Scientific, Virgo, and KAGRA Collaborations) 2026, arXiv:2612.23218 (14 Dec 2026); Zenodo 10.5281/zenodo.24369472",
        "n_sirens_total": 303,
        "audit_verdict": "MODEL_DEPENDENT_COMPARISON_NOT_DIRECT_TEP_TEST",
        "canonical_tep_bookkeeping": {
            "propagation_law": "D_L^GW(z_T) = D_L^EM(z_T) / (1+z_T) at canonical amplitude a=1",
            "detector_mass_law": "m_det = M_0 (1+z_T)^(1 - 2a + 3 eps) = M_0 (1+z_T)^(3 eps - 1) at a=1",
            "interpretation": "The propagation endpoint factor -1 and the interior-tracking term 3 eps cannot be separated. The earlier expression m_det = m_src (1+z_EM)^(3 eps) omitted the propagation endpoint factor and is therefore not the canonical Rule-16 bookkeeping.",
        },
        "naive_stationary_population_inversion_diagnostic": {
            "definition": "If a stationary intrinsic mass scale is imposed, the formal GR spectral inversion is 1+z_spec = m_det/M_0 = (1+z_T)^(3 eps - 1).",
            "purpose": "This is a degeneracy diagnostic only, not a population likelihood and not a prediction of Xi_0.",
            "rows": inversion_rows,
        },
        "lvk_priors_table_12": {
            "Xi_0": "LogU(0.1, 10) [excludes canonical Xi_0 -> 0 boundary a priori]",
            "n": "U(0.1, 10)",
            "H_0_km_s_Mpc": "U(10, 120)",
            "Omega_m0_fixed": 0.3065,
            "analysis_mode_in_table_5": "Dark spectral sirens only (no galaxy catalog redshifts in Xi_0-n runs)",
        },
        "lvk_table_5_reported_spectral_siren_constraints": {
            "FullPop_4p0": {"Xi_0_median_68CI": "1.1 (+0.4/-0.3)", "Xi_0_90CI": "1.1 (+0.9/-0.7)", "H0_median_68CI": "73.7 (+23.1/-17.4)"},
            "FullPop_3_Peaks": {"Xi_0_median_68CI": "1.2 (+0.5/-0.3)", "Xi_0_90CI": "1.2 (+1.3/-0.5)", "H0_median_68CI": "70.8 (+21.9/-16.2)"},
            "B_Spline": {"Xi_0_median_68CI": "1.3 (+0.7/-0.4)", "Xi_0_90CI": "1.3 (+1.9/-0.8)", "H0_median_68CI": "76.5 (+23.9/-21.7)"},
            "gr_position": "Xi_0 = 1 lies inside the reported 68.3% credible interval; the LVK analysis reports no evidence for deviations from GR.",
        },
        "why_no_xi_app_single_redshift_comparison": [
            "Xi_0 is a constant asymptotic Belgacem hyperparameter inferred hierarchically across the full population, not the distance ratio at one redshift.",
            "The correct TEP mass coordinate depends on z_T and the exponent 3 eps - 1, not on z_EM through 3 eps alone.",
            "At eps <= 1/3 the naive stationary-population inversion does not define a positive spectral redshift at z_T = 0.30, so the old analytic cancellation formula is outside its domain.",
            "The LVK prior Xi_0 ~ LogU(0.1,10) excludes the canonical TEP endpoint Xi(z) = (1+z)^-1, whose Belgacem limit is Xi_0 -> 0.",
        ],
        "defensible_inference": (
            "The LVK 303-siren posterior is a competing analysis conditioned on the stationary GR mass-redshift assumption. "
            "It neither corroborates nor falsifies the coupled TEP model. A decisive test requires a hierarchical spectral-siren "
            "reanalysis using event-level posterior samples, the injection-estimated selection function, and the canonical TEP mass-distance bookkeeping."
        ),
        "lvk_table_4_galaxy_catalog_vs_spectral_log10_bayes_factors": {
            "reference_baseline": "FullPop-4.0 spectral siren (0.00 +/- 0.08)",
            "FullPop_4p0": {
                "spectral": "0.00 +/- 0.08",
                "GLADE_plus_Ks_lum_weighted": "-0.16 +/- 0.08",
                "DES_r_lum_weighted": "-0.10 +/- 0.08",
                "DELVE_r_lum_weighted": "-0.23 +/- 0.08",
            },
            "FullPop_3_Peaks": {
                "spectral": "+0.08 +/- 0.08",
                "GLADE_plus_Ks_lum_weighted": "-0.02 +/- 0.09",
                "DES_r_lum_weighted": "0.00 +/- 0.08",
                "DELVE_r_lum_weighted": "-0.25 +/- 0.08",
            },
            "interpretation": (
                "These evidence shifts are contextual information about galaxy-catalog/spectral-siren systematics. "
                "They are not independent evidence for TEP because the underlying runs use GR mass-redshift bookkeeping "
                "and standard-propagation galaxy-catalog likelihoods."
            ),
        },
    }

def main() -> dict:
    print_status("[STEP 10 GWTC-6.0] Evaluating retrospective O4c split & LVK 303-siren model dependence...", "PROCESS")
    train_ev, o4c_ev, provenance = load_datasets()
    comb_ev = train_ev + o4c_ev

    assert len(train_ev) == 266, f"Expected 266 GWTC-1..5.0 m2>=5 events, got {len(train_ev)}"
    assert len(o4c_ev) == 66, f"Expected 66 unseen O4c BBH events, got {len(o4c_ev)}"
    assert len(comb_ev) == 332

    _, A_tr = s09n.empirical_mdet_min(
        np.array([e["d"] for e in train_ev]),
        np.array([e["mc"] * (1.0 + e["z_L"]) for e in train_ev]),
        10.0,
        1.2,
    )
    A_te = A_tr  # Never tune the selection scale on O4c.
    if len({e["name"] for e in comb_ev}) != len(comb_ev) or not all(e["name"] for e in comb_ev):
        raise ValueError("Missing or duplicate event identifier")
    prior_ids = {e["name"] for e in train_ev}
    if prior_ids.intersection(e["name"] for e in o4c_ev) or any(e["mc"] < 5 for e in o4c_ev):
        raise ValueError("Holdout overlaps training or violates the mass cut")
    _, A_cb = s09n.empirical_mdet_min(
        np.array([e["d"] for e in comb_ev]),
        np.array([e["mc"] * (1.0 + e["z_L"]) for e in comb_ev]),
        10.0,
        1.2,
    )

    # 1. Out-of-sample GWTC-1..5.0 (z_L < 0.4) -> unseen GWTC-6.0 O4c (z_L >= 0.4)
    tr_lo = [e for e in train_ev if e["z_L"] < Z_SPLIT]
    te_lo = [e for e in o4c_ev if e["z_L"] < Z_SPLIT]
    te_hi = [e for e in o4c_ev if e["z_L"] >= Z_SPLIT]
    assert len(tr_lo) == 135 and len(te_lo) == 32 and len(te_hi) == 34

    oos_gr = evaluate_mfg_train_test(tr_lo, te_hi, A_tr, A_te, "GR")
    oos_km1 = evaluate_mfg_train_test(tr_lo, te_hi, A_tr, A_te, "GR_km1")
    oos_eps_scan = {}
    eps_points = [0.0, 0.10, 0.15, 0.197, 0.20, 0.25, 0.30, 1.0 / 3.0]
    oos_vecs = {}
    oos_km1_vecs = {}
    for ep in eps_points:
        sc = evaluate_mfg_train_test(tr_lo, te_hi, A_tr, A_te, "TEP", eps=ep)
        diff_gr = sc["ll_high_vec"] - oos_gr["ll_high_vec"]
        diff_km1 = sc["ll_high_vec"] - oos_km1["ll_high_vec"]
        wins = int(np.sum(diff_gr > 0.0))

        key = f"eps_{ep:.4f}".rstrip("0").rstrip(".") if ep > 0 else "eps_0"
        oos_vecs[key] = diff_gr
        oos_km1_vecs[key] = diff_km1
        oos_eps_scan[key] = {
            "eps": round(ep, 6),
            "alpha_train_low": round(sc["alpha"], 4),
            "beta_train_low_M_sun": round(sc["beta_M_sun"], 2),
            "ll_high_total": round(sc["ll_high_total"], 4),
            "dll_vs_stationary_GR": round(float(np.sum(diff_gr)), 4),
            "dll_vs_GR_k_minus1": round(float(np.sum(diff_km1)), 4),
            "event_wins_vs_GR": wins,
            "event_wins_vs_GR_k_minus1": int(np.sum(diff_km1 > 0.0)),
            "n_scored_high_z": len(te_hi),
            "win_fraction": round(wins / len(te_hi), 4),

        }

    per_event_o4c_hi = []
    for idx, ev in enumerate(te_hi):
        per_event_o4c_hi.append({
            "name": ev["name"],
            "m2_src_GR_M_sun": ev["m2"],
            "chirp_src_GR_M_sun": ev["chirp"],
            "d_L_Mpc": ev["d"],
            "z_L": round(ev["z_L"], 4),
            "z_T": round(ev["z_T"], 4),
            "dll_eps020_vs_GR": round(float(oos_vecs["eps_0.2"][idx]), 4),
            "dll_eps025_vs_GR": round(float(oos_vecs["eps_0.25"][idx]), 4),
            "dll_eps025_vs_GR_k_minus1": round(float(oos_km1_vecs["eps_0.25"][idx]), 4),
            "dll_eps030_vs_GR": round(float(oos_vecs["eps_0.3"][idx]), 4),
        })

    # 2. Cumulative GWTC-1..6.0 (N = 332, N_low = 167, N_high = 165) smooth MFG (Theta_0 = 2.68)
    cb_lo = [e for e in comb_ev if e["z_L"] < Z_SPLIT]
    cb_hi = [e for e in comb_ev if e["z_L"] >= Z_SPLIT]
    assert len(cb_lo) == 167 and len(cb_hi) == 165

    # Catalogue medians can violate the assumed antenna support. Explicitly
    # restrict the pooled sensitivity rather than scoring impossible events.
    def supported(e):
        mass = e["mc"] * (1 + e["z_L"])
        scale = A_cb * e["d"]**1.2
        return mass > scale * (THETA0_FC / 4)**1.2
    excluded = [e["name"] for e in comb_ev if not supported(e)]
    cb_lo,cb_hi=([e for e in group if supported(e)] for group in (cb_lo,cb_hi))
    cb_gr = evaluate_mfg_train_test(cb_lo, cb_hi, A_cb, A_cb, "GR")
    cb_km1 = evaluate_mfg_train_test(cb_lo, cb_hi, A_cb, A_cb, "GR_km1")
    cb_eps_scan = {}
    for ep in [0.0, 0.15, 0.197, 0.20, 0.25, 0.30, 1.0 / 3.0]:
        sc = evaluate_mfg_train_test(cb_lo, cb_hi, A_cb, A_cb, "TEP", eps=ep)
        diff_gr = sc["ll_high_vec"] - cb_gr["ll_high_vec"]
        diff_km1 = sc["ll_high_vec"] - cb_km1["ll_high_vec"]
        wins = int(np.sum(diff_gr > 0.0))
        key = f"eps_{ep:.4f}".rstrip("0").rstrip(".") if ep > 0 else "eps_0"
        cb_eps_scan[key] = {
            "eps": round(ep, 6),
            "alpha_low": round(sc["alpha"], 4),
            "beta_low_M_sun": round(sc["beta_M_sun"], 2),
            "ll_high_total": round(sc["ll_high_total"], 4),
            "dll_vs_stationary_GR": round(float(np.sum(diff_gr)), 4),
            "dll_vs_GR_k_minus1": round(float(np.sum(diff_km1)), 4),
            "event_wins_vs_GR": wins,
        }

    # 3. Cumulative m_2 >= 8 M_sun step-envelope check (N = 285) & low-z GR slope restoration
    train_m2_8 = [e for e in train_ev if e["mc"] >= 8.0]
    comb_m2_8 = [e for e in comb_ev if e["mc"] >= 8.0]
    o4c_low_m2_8 = [e for e in te_lo if e["mc"] >= 8.0]
    r8_gwtc5 = s09n.run_test(train_m2_8, Z_SPLIT, m_cut_min=8.0)
    r8_comb_base = s09n.run_test(comb_m2_8, Z_SPLIT, m_cut_min=8.0)
    r8_comb_eps025 = s09n.run_test(comb_m2_8, Z_SPLIT, amp=1.0, eps_track=0.25, m_cut_min=8.0)
    r8_comb_km1 = s09n.run_test(comb_m2_8, Z_SPLIT, k_evo=-1.0, m_cut_min=8.0)

    m2_ge_8_cumulative_audit = {
        "n_gwtc1_to_5": len(train_m2_8),
        "n_gwtc1_to_6": len(comb_m2_8),
        "n_low_gwtc1_to_5": r8_gwtc5["n_low"],
        "n_low_gwtc1_to_6": r8_comb_base["n_low"],
        "n_high_gwtc1_to_6": r8_comb_base["n_high"],
        "n_o4c_low_z_total": len(te_lo),
        "n_o4c_low_z_passing_m2_ge_8": len(o4c_low_m2_8),
        "gwtc1_to_5_unconstrained_GR_fit_low": {
            "alpha": float(f"{r8_gwtc5['GR']['fit_low']['alpha']:.3e}"),
            "beta_M_sun": round(float(r8_gwtc5["GR"]["fit_low"]["beta"]), 3),
            "hit_lower_optimization_bound": bool(r8_gwtc5["GR"]["fit_low"]["alpha"] < 1e-4),
        },
        "gwtc1_to_6_unconstrained_GR_fit_low": {
            "alpha": round(float(r8_comb_base["GR"]["fit_low"]["alpha"]), 4),
            "beta_M_sun": round(float(r8_comb_base["GR"]["fit_low"]["beta"]), 3),
            "hit_lower_optimization_bound": bool(r8_comb_base["GR"]["fit_low"]["alpha"] < 1e-4),
        },
        "gwtc1_to_6_TEP_eps025_fit_low": {
            "alpha": round(float(r8_comb_eps025["TEP"]["fit_low"]["alpha"]), 4),
            "beta_M_sun": round(float(r8_comb_eps025["TEP"]["fit_low"]["beta"]), 3),
        },
        "dll_TEP_eps025_vs_stationary_GR": round(
            float(r8_comb_eps025["TEP"]["ll_high_total"] - r8_comb_base["GR"]["ll_high_total"]), 4
        ),
        "dll_TEP_eps025_vs_GR_k_minus1": round(
            float(r8_comb_eps025["TEP"]["ll_high_total"] - r8_comb_km1["GR"]["ll_high_total"]), 4
        ),
        "dll_TEP_eps0_vs_stationary_GR": round(float(r8_comb_base["dll_TEP_minus_GR_high"]), 4),
        "below_envelope_low": r8_comb_base["below_envelope_low"],
        "below_envelope_high": r8_comb_base["below_envelope_high"],
        "explanation": "Pooled sensitivity only. The empirical envelope permits finite penalties outside support.",
    }

    # 4. Tiwari (2026) discrete chirp-mass ladder on unseen 66 O4c events & cumulative GWTC-1..6.0
    # Build full chirp-mass >= 5 cumulative list from GWTC-1..5.0 + O4c
    raw_old_all = json.loads(COMBINED_GWTC5_PATH.read_text(encoding="utf-8"))["events"]
    old_chirp5 = []
    for e in raw_old_all:
        ch = e.get("chirp_mass_source")
        dv = e.get("luminosity_distance")
        sn = e.get("network_matched_filter_snr")
        if not ch or float(ch) < 5.0 or not dv or not sn or float(sn) <= 0.0:
            continue
        zc = e.get("redshift")
        zL_v = float(zc) if zc and float(zc) > 0.0 else float(s09n._z_of_d(float(dv)))
        zT_v = float(s09n._z_true_of_d(float(dv)))
        old_chirp5.append({"chirp": float(ch), "z_L": zL_v, "z_T": zT_v})

    tiwari_o4c_unseen = compute_tiwari_ladder(o4c_ev, z_split=0.35, r_step=1.95)
    tiwari_cumulative = compute_tiwari_ladder(old_chirp5 + o4c_ev, z_split=0.35, r_step=1.95)

    # 5. LVK 303-siren spectral-siren Xi_0 resolution
    lvk_303_siren = compute_lvk_303_siren_xi0_analysis()

    result = {
        "step": "10_gwtc6_o4c_and_303siren",
        "title": "GWTC-6.0 O4c Out-of-Sample Population Test and LVK 303-Siren Model-Dependence Audit",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": provenance,
        "code_sha256": {p.name: _sha256(p) for p in
                        (Path(__file__), Path(s09n.__file__), Path(__file__).with_name("o4c_calibration.py"))},
        "paired_bootstrap": bootstrap_scores(tr_lo, te_hi, A_tr, THETA0_FC),
        "coupled_floor_sensitivity": calibrate(tr_lo,te_hi,A_tr,THETA0_FC,eps_points,coupled=True),
        "conditional_calibration": calibrate(tr_lo,te_hi,A_tr,THETA0_FC,eps_points),
        "out_of_sample_gwtc6_o4c_mfg_m2_ge_5": {
            "scope": "Common detector-mass normalization. See conditional_calibration for simulated tails.",
            "selection_model": "Smooth Mandel-Farr-Gair (2019) / Finn-Chernoff (1993) antenna integral (Theta_0 = 2.68)",
            "n_train_gwtc1_to_5_total": len(train_ev),
            "n_train_gwtc1_to_5_low_z": len(tr_lo),
            "n_test_o4c_total": len(o4c_ev),
            "n_test_o4c_low_z": len(te_lo),
            "n_test_o4c_high_z_scored": len(te_hi),
            "z_split": Z_SPLIT,
            "threshold_A_train": round(float(A_tr), 6),
            "threshold_A_o4c": round(float(A_te), 6),
            "GR_stationary_baseline": {
                "alpha_train_low": round(oos_gr["alpha"], 4),
                "beta_train_low_M_sun": round(oos_gr["beta_M_sun"], 2),
                "ll_high_total": round(oos_gr["ll_high_total"], 4),
            },
            "GR_evolving_k_minus1": {
                "alpha_train_low": round(oos_km1["alpha"], 4),
                "beta_train_low_M_sun": round(oos_km1["beta_M_sun"], 2),
                "ll_high_total": round(oos_km1["ll_high_total"], 4),
            },
            "host_mixture_prediction_75spiral_25bulge_nsc_eps": 0.197,
            "TEP_eps_scan": oos_eps_scan,
            "per_event_unseen_o4c_high_z": per_event_o4c_hi,
        },
        "cumulative_gwtc1_to_6_mfg_m2_ge_5": {
            "n_total": len(comb_ev),
            "excluded_outside_antenna_support": excluded,
            "scope": "Pooled sensitivity with a pooled envelope, not a holdout.",
            "n_low": len(cb_lo),
            "n_high": len(cb_hi),
            "z_split": Z_SPLIT,
            "threshold_A_combined": round(float(A_cb), 6),
            "GR_stationary_ll_high": round(cb_gr["ll_high_total"], 4),
            "GR_k_minus1_ll_high": round(cb_km1["ll_high_total"], 4),
            "TEP_eps_scan": cb_eps_scan,
        },
        "cumulative_gwtc1_to_6_step_m2_ge_8": m2_ge_8_cumulative_audit,
        "tiwari_2026_chirp_mass_ladder_o4c": {
            "unseen_o4c_66_bbh": tiwari_o4c_unseen,
            f"cumulative_gwtc1_to_6_{tiwari_cumulative['n_events']}_bbh": tiwari_cumulative,
        },
        "lvk_303_siren_spectral_xi0_resolution": lvk_303_siren,
    }

    OUTPUT_PATH.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for null in ("GR", "drift"):
        row = result["conditional_calibration"][null]["by_epsilon"]["0.25"]
        print_status(f"O4c eps=0.25 vs {null} wins={row['wins']}/{len(te_hi)} "
                     f"dll={row['delta_log_score']:+.3f} scan p={row['scan_score_p']:.5f}", "INFO")
    print_status(
        f"  Cumulative GWTC-1..6.0 MFG (N={len(cb_lo)+len(cb_hi)}, N_hi={len(cb_hi)}): eps=0.25 dll={cb_eps_scan['eps_0.25']['dll_vs_stationary_GR']:+.2f} vs GR "
        f"({cb_eps_scan['eps_0.25']['dll_vs_GR_k_minus1']:+.2f} vs k=-1); eps=0 dll={cb_eps_scan['eps_0']['dll_vs_stationary_GR']:+.2f}",
        "INFO",
    )
    print_status(
        f"  Cumulative m2>=8 step (N=285): alpha_GR={m2_ge_8_cumulative_audit['gwtc1_to_6_unconstrained_GR_fit_low']['alpha']:.3f}, "
        f"eps=0.25 dll={m2_ge_8_cumulative_audit['dll_TEP_eps025_vs_stationary_GR']:+.2f} vs GR "
        f"({m2_ge_8_cumulative_audit['dll_TEP_eps025_vs_GR_k_minus1']:+.2f} vs k=-1)",
        "INFO",
    )
    print_status(
        f"  Tiwari O4c (N=66, r=1.95): GR drift={tiwari_o4c_unseen['GR']['phase_drift_hi_vs_lo_deg']:.1f} deg -> "
        f"TEP(eps=1/3)={tiwari_o4c_unseen['TEP_by_eps']['eps_0.33_exact_third']['phase_drift_hi_vs_lo_deg']:.1f} deg, "
        f"TEP(eps=0.40)={tiwari_o4c_unseen['TEP_by_eps']['eps_0.40']['phase_drift_hi_vs_lo_deg']:.1f} deg",
        "INFO",
    )
    print_status(
        "  LVK 303-siren audit: stationary-GR Xi_0 posterior is a competing "
        "mass-assumption analysis, not direct TEP corroboration.",
        "INFO",
    )
    print_status(f"[STEP 10 GWTC-6.0] Complete. Output written to {OUTPUT_PATH}", "SUCCESS")
    return result


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_10_gwtc6_o4c_and_303siren", log_dir / "step_10_gwtc6_o4c_and_303siren.log")
    set_step_logger(logger)
    main()
