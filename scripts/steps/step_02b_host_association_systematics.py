#!/usr/bin/env python3
"""
TEP-LVK Step 02b — Host-Association Systematics: Concordance-Bias Injection
and Misassociation Quantification

The dark-siren host association of step_02 (i) cone-searches a disc of the
90%-CR equivalent area around the skymap peak, (ii) pre-filters candidates by
a broad GW-distance compatibility window (0.1 <= d_L^LCDM(z_gal)/d_L^GW <= 10.0),
(iii) ranks survivors by the 3D skymap posterior, which evaluates each galaxy's
LCDM luminosity distance against the pixel-level Gaussian distance posterior,
and (iv) quality-gates the top candidate on 0.5 <= d_L ratio <= 2.0. Stages
(ii)-(iv) evaluate distance consistency under the fiducial cosmology, so a
referee can ask how much of a true A(z)-type distortion of the distance-redshift
relation the selection absorbs before the data ever reach the cosmological test.

This step quantifies that absorption on the real data:

  1. Cone coverage. The fraction of each skymap's probability inside the
     queried disc, p_cone, is computed exactly by pixel summation. For annular
     (ring) localizations the peak-centered disc captures only part of the 90%
     region.

  2. Misassociation probability. For each event the posterior weight w_top of
     the selected host is P(host = top | host among listed candidates), so
     P_misassoc = 1 - p_cone * w_top is a lower bound on the single-host
     misassociation probability (catalog incompleteness inside the cone can
     only degrade it further).

  3. Injection-retention simulation. For a grid of injected amplitudes phi0_inj
     of the corpus endpoint template A(z) = exp(beta_A * phi0 * ((1+z)^n - 1)),
     the skymap distance posterior is shifted per pixel by
     distmu_p -> distmu_p * A_inj(z_LCDM(distmu_p)) (fractional precision
     preserved), and the exact step-02 selection machinery is re-run on the
     same real candidate lists. Quantities recorded per event and amplitude:
       - retained fraction f = 1 - dln(d_sel)/dln(A_inj): 0 means the selection
         fully absorbs the injected distortion by switching to a
         LCDM-concordant host; 1 means the assigned redshift is unchanged and
         the full injected signal survives into the d_L-z test;
       - posterior-mean analogue (re-weighting absorption);
       - host-identity change and quality-gate survival (sample-composition
         bias: demotion to the circular GWOSC fallback);
       - the fiducial host's rank/weight under the injection.

No galaxy catalogs are re-queried and no redshifts are re-assigned: this is a
selection-function measurement on the realized data products.

Output:
  results/outputs/step_02b_host_association_systematics.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import healpy as hp
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts import dark_siren as ds
from core import cosmology as tep_cosmo
from core import constants as tep_const

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_02b_host_association_systematics.json"
STEP02_OUTPUT = RESULTS_DIR / "step_02_independent_redshifts.json"
SKYMAP_DIR = DATA_DIR / "skymaps"
SKYMAP_MAPPING = DATA_DIR / "skymap_event_mapping.json"

H0_FID = 70.0          # step_02 window/ranking cosmology
WINDOW_LO, WINDOW_HI = 0.1, 10.0    # step_02 distance-compatibility window
GATE_LO, GATE_HI = 0.5, 2.0         # step_02 "independent" quality gate
BETA_A = tep_const.BETA_A           # -1.0
N_INDEX = 1.0                       # derived density-scaling index (issue 22-7)

# Injected amplitudes: phi0 = 0.013 is the corpus-fixed template; the grid
# spans +-100x to map the selection transfer function to the window edge.
PHI0_GRID = [-1.30, -0.65, -0.26, -0.13, -0.065, -0.013,
             0.0,
             0.013, 0.026, 0.065, 0.13, 0.26, 0.65, 1.30]
INJECTION_GRID = PHI0_GRID + ["canonical"]


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def build_z_of_d():
    """Monotone interpolation z -> d_L^LCDM inversion table."""
    zgrid = np.concatenate([[0.0], np.logspace(-4, np.log10(5.0), 4096)])
    dgrid = np.array([tep_cosmo.luminosity_distance_lcdm(z, H0_FID) for z in zgrid])
    return zgrid, dgrid


ZGRID, DGRID = build_z_of_d()


def z_of_d(d):
    d = np.asarray(d, dtype=float)
    return np.interp(d, DGRID, ZGRID)


def A_inj(z, phi0):
    """Inject the template or the exact canonical endpoint ratio."""
    if phi0 == "canonical":
        return 1.0 / (1.0 + np.asarray(z))
    return np.exp(BETA_A * phi0 * (np.power(1.0 + z, N_INDEX) - 1.0))


def event_galaxy_arrays(galaxies, sm):
    """Per-candidate arrays at the galaxy's own skymap pixel."""
    nside = sm["nside"]
    prob, distmu, distsigma, valid = sm["prob"], sm["distmu"], sm["distsigma"], sm["valid"]
    rows = []
    for g in galaxies:
        z = g.get("redshift")
        if z is None or z <= 0:
            continue
        theta = np.radians(90.0 - float(g.get("dec_deg", 0.0)))
        phi = np.radians(float(g.get("ra_deg", 0.0)))
        pix = hp.ang2pix(nside, theta, phi)
        rows.append((g, z, pix))
    if not rows:
        return None
    gals = [r[0] for r in rows]
    z_g = np.array([r[1] for r in rows])
    pix_g = np.array([r[2] for r in rows])
    psky = prob[pix_g]
    mu = distmu[pix_g]
    sig = distsigma[pix_g]
    ok = (
        valid[pix_g] & (psky > 0) & np.isfinite(mu) & (mu > 0)
        & np.isfinite(sig) & (sig > 0)
    )
    d_g = np.array([tep_cosmo.luminosity_distance_lcdm(z, H0_FID) for z in z_g])
    return dict(gals=gals, z=z_g, pix=pix_g, psky=psky, mu=mu, sig=sig, ok=ok, d=d_g)


def select_host(arr, mu_obs, sig_obs, dl_win, d_g_override=None):
    """
    Re-run the step-02 selection machinery on a (possibly shifted) distance
    posterior described per-galaxy by mu_obs/sig_obs:
      window on d_gal/dl_win, then weight = p_sky * N(d_gal | mu_obs, sig_obs).
    d_g_override replaces the per-galaxy LCDM distances (used for the
    dual-frame consistency diagnostic: TEP-referenced kernel). Returns dict
    with selection result, or None if no valid candidate.
    """
    d_g = arr["d"] if d_g_override is None else np.asarray(d_g_override)
    psky, ok = arr["psky"], arr["ok"].copy()
    if dl_win is not None and dl_win > 0:
        ratio = d_g / dl_win
        ok &= (ratio >= WINDOW_LO) & (ratio <= WINDOW_HI)
    if not np.any(ok):
        return None
    logp = np.full(len(d_g), -np.inf)
    logp[ok] = np.log(psky[ok]) + norm.logpdf(d_g[ok], loc=mu_obs[ok], scale=sig_obs[ok])
    finite = np.isfinite(logp)
    if not np.any(finite):
        return None
    lnorm = np.logaddexp.reduce(logp[finite])
    w = np.exp(logp - lnorm)
    w[~finite] = 0.0
    itop = int(np.argmax(w))
    ratio_top = d_g[itop] / mu_obs[itop] if mu_obs[itop] > 0 else np.nan
    return {
        "idx_top": itop,
        "w": w,
        "w_top": float(w[itop]),
        "z_sel": float(arr["z"][itop]),
        "d_sel": float(d_g[itop]),
        "name_top": arr["gals"][itop].get("name"),
        "dl_ratio_top": float(ratio_top),
        "gate_pass": bool(GATE_LO <= ratio_top <= GATE_HI),
        "n_windowed": int(np.sum(ok)),
    }


def main():
    print_status("[STEP 02b] Host-association systematics: concordance-bias injection...", "PROCESS")

    step02 = load_json_safe(STEP02_OUTPUT)
    mapping = load_json_safe(SKYMAP_MAPPING) or {}
    if not step02:
        print_status("  [FAIL] step_02 output not found. Run step_02 first.", "ERROR")
        sys.exit(1)

    dl_lcdm = lambda z: tep_cosmo.luminosity_distance_lcdm(z, H0_FID)

    per_event = []
    fidelity_max_dw = 0.0
    n_fid_checks = 0

    for e in step02["events"]:
        if e.get("method") != "dark_siren" or not e.get("dark_galaxies"):
            continue
        name = e["event_name"]
        gid = mapping.get(name) or mapping.get((name or "").split("-")[0])
        skymap_path = SKYMAP_DIR / f"{gid}_bayestar.fits.gz" if gid else None
        if not (skymap_path and skymap_path.exists()):
            continue
        ra_c, dec_c, rad = e.get("skymap_center_ra"), e.get("skymap_center_dec"), e.get("skymap_radius_deg")
        if ra_c is None or dec_c is None or rad is None:
            continue

        sm = ds.read_skymap(str(skymap_path))
        theta_c = np.radians(90.0 - dec_c)
        phi_c = np.radians(ra_c)
        pix_cone = hp.query_disc(sm["nside"], hp.ang2vec(theta_c, phi_c), np.radians(rad), inclusive=True)
        p_cone = float(sm["prob"][pix_cone].sum())
        # Queried probability mass: with multi-disc coverage the catalog
        # search enclosed ~skymap_prob_covered of the 90% region, not just
        # the peak-centred reference disc.
        cov_frac = e.get("skymap_prob_covered")
        p_query = 0.90 * cov_frac if cov_frac else p_cone

        arr = event_galaxy_arrays(e["dark_galaxies"], sm)
        if arr is None or not np.any(arr["ok"]):
            continue

        dl_gw = e.get("d_L_Mpc") if e.get("d_L_Mpc") and e["d_L_Mpc"] > 0 else None

        # ---- Fiducial (unshifted) selection: reproduce the pipeline exactly ----
        fid = select_host(arr, arr["mu"], arr["sig"], dl_gw)
        if fid is None:
            continue

        # Fidelity self-check against the stored posterior when available
        stored_post = e.get("redshift_posterior")
        if stored_post:
            dw = abs(fid["w_top"] - stored_post[0]["weight"])
            fidelity_max_dw = max(fidelity_max_dw, dw)
            n_fid_checks += 1

        w_fid = fid["w"]
        lnd_g = np.log(arr["d"])
        lnd_fid_sel = np.log(fid["d_sel"])
        lnd_post_fid = float(np.sum(w_fid * lnd_g))
        z_fid_sel = fid["z_sel"]
        name_fid = fid["name_top"]

        # Event-scale injected shift anchor: ln A at the catalog distance scale
        # (fall back to the selected host's distance if no d_L summary exists).
        d_anchor = dl_gw if dl_gw else fid["d_sel"]
        z_anchor = float(z_of_d(d_anchor))

        # ---- Dual-frame counterfactual (unshifted data) ----
        # If association had been TEP-referenced at the corpus template
        # (each galaxy's predicted observed distance is A(z)*d_LCDM(z)),
        # which host is selected and how far does its redshift move?  This
        # measures the frame-dependence of the redshift assignment itself.
        d_g_tep = arr["d"] * A_inj(arr["z"], 0.013)
        sel_tep = select_host(arr, arr["mu"], arr["sig"], dl_gw,
                              d_g_override=d_g_tep)
        frame_diag = None
        if sel_tep is not None:
            w_tep = sel_tep["w"]
            lnd_post_tep = float(np.sum(w_tep * np.log(arr["d"])))
            frame_diag = {
                "phi0_ref": 0.013,
                "z_sel_tep_frame": sel_tep["z_sel"],
                "host_tep_frame": sel_tep["name_top"],
                "w_top_tep_frame": sel_tep["w_top"],
                "host_changed": bool(sel_tep["name_top"] != name_fid),
                "delta_z_sel": float(sel_tep["z_sel"] - z_fid_sel),
                "delta_lnd_post": float(lnd_post_tep - lnd_post_fid),
            }

        ev = {
            "event_name": name,
            "quality": e.get("quality"),
            "n_galaxies": len(arr["gals"]),
            "skymap_nside": int(sm["nside"]),
            "p_cone": p_cone,
            "w_top": fid["w_top"],
            "z_sel_fid": z_fid_sel,
            "host_fid": name_fid,
            "host_posterior_ratio": e.get("host_posterior_ratio"),
            "p_misassoc_inlist": 1.0 - fid["w_top"],
            "p_misassoc_lower_bound": 1.0 - p_query * fid["w_top"],
            "tep_frame_counterfactual": frame_diag,
            "injections": [],
        }

        for phi0 in INJECTION_GRID:
            # Shift the distance posterior per galaxy pixel: the observed GW
            # distance of a source at z becomes A(z) * d_LCDM(z) under the
            # corpus endpoint map, so each pixel's posterior moves by the
            # factor evaluated at its own LCDM-implied redshift.
            if phi0 == 0.0:
                mu_s, sig_s = arr["mu"], arr["sig"]
                dl_shift = dl_gw
            else:
                s_pix = A_inj(z_of_d(arr["mu"]), phi0)
                mu_s = arr["mu"] * s_pix
                sig_s = arr["sig"] * s_pix
                dl_shift = dl_gw * float(A_inj(z_of_d(dl_gw), phi0)) if dl_gw else None

            sel = select_host(arr, mu_s, sig_s, dl_shift)
            if sel is None:
                ev["injections"].append({"phi0_inj": phi0, "no_candidate": True})
                continue

            delta_sel = float(np.log(sel["d_sel"]) - lnd_fid_sel)
            lnd_post_inj = float(np.sum(sel["w"] * lnd_g))
            delta_post = lnd_post_inj - lnd_post_fid

            delta_inj = float(np.log(A_inj(z_anchor, phi0)))           # event-scale
            delta_inj_post = float(np.sum(w_fid * np.log(A_inj(z_of_d(arr["mu"]), phi0))))

            # Rank of the fiducial host under the injection
            fid_idx = next((i for i, g in enumerate(arr["gals"]) if g.get("name") == name_fid), None)
            w_fidhost_inj = float(sel["w"][fid_idx]) if fid_idx is not None else None
            rank_fidhost = (
                int(np.sum(sel["w"] > sel["w"][fid_idx]) + 1) if fid_idx is not None else None
            )

            ev["injections"].append({
                "phi0_inj": phi0,
                "delta_inj_lnd": delta_inj,
                "delta_inj_post": delta_inj_post,
                "delta_lnd_sel": delta_sel,
                "delta_lnd_postmean": delta_post,
                "retention_point": (1.0 - delta_sel / delta_inj) if abs(delta_inj) > 1e-12 else None,
                "retention_postmean": (1.0 - delta_post / delta_inj_post) if abs(delta_inj_post) > 1e-12 else None,
                "z_sel": sel["z_sel"],
                "z_sel_fid": z_fid_sel,
                "host_changed": sel["name_top"] != name_fid,
                "gate_pass": sel["gate_pass"],
                "dl_ratio_top": sel["dl_ratio_top"],
                "w_fidhost": w_fidhost_inj,
                "rank_fidhost": rank_fidhost,
                "n_windowed": sel["n_windowed"],
            })

        per_event.append(ev)
        del sm
        print_status(
            f"  [INFO] {name}: p_cone={p_cone:.3f} w_top={fid['w_top']:.3f} "
            f"P_mis>={ev['p_misassoc_lower_bound']:.3f} ({e.get('quality')})",
            "INFO",
        )

    # ---------------- Aggregate ----------------
    def agg(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals:
            return {}
        v = np.asarray(vals, dtype=float)
        return {"median": float(np.median(v)), "mean": float(np.mean(v)),
                "p16": float(np.percentile(v, 16)), "p84": float(np.percentile(v, 84)),
                "min": float(v.min()), "max": float(v.max()), "n": len(v)}

    by_phi = {}
    for phi0 in INJECTION_GRID:
        rows = []
        for ev in per_event:
            inj = next((i for i in ev["injections"] if i["phi0_inj"] == phi0 and not i.get("no_candidate")), None)
            if inj:
                rows.append({**inj, "quality": ev["quality"]})
        if not rows:
            continue
        indep = [r for r in rows if r["quality"] == "independent"]
        by_phi[str(phi0)] = {
            "n_events": len(rows),
            "retention_point": agg(rows, "retention_point"),
            "retention_postmean": agg(rows, "retention_postmean"),
            "host_change_fraction": float(np.mean([r["host_changed"] for r in rows])),
            "gate_survival_fraction": float(np.mean([r["gate_pass"] for r in rows])),
            "w_fidhost_median": float(np.median([r["w_fidhost"] for r in rows if r["w_fidhost"] is not None])),
            "n_independent": len(indep),
            "retention_point_independent": agg(indep, "retention_point"),
            "host_change_fraction_independent": (
                float(np.mean([r["host_changed"] for r in indep])) if indep else None
            ),
            "gate_survival_independent": (
                float(np.mean([r["gate_pass"] for r in indep])) if indep else None
            ),
        }
        # Ensemble absorbed fraction: total shift absorbed by re-selection
        # divided by total injected shift (robust to small per-event
        # denominators). 0 = full transmission of the distortion into the
        # d_L-z relation; 1 = full absorption into concordant hosts.
        num_sel = sum(r["delta_lnd_sel"] for r in rows)
        den_sel = sum(r["delta_inj_lnd"] for r in rows)
        num_post = sum(r["delta_lnd_postmean"] for r in rows)
        den_post = sum(r["delta_inj_post"] for r in rows)
        by_phi[str(phi0)]["absorbed_fraction_point_ensemble"] = (
            float(num_sel / den_sel) if abs(den_sel) > 1e-12 else None
        )
        by_phi[str(phi0)]["absorbed_fraction_postmean_ensemble"] = (
            float(num_post / den_post) if abs(den_post) > 1e-12 else None
        )
        indep_rows = indep
        num_sel_i = sum(r["delta_lnd_sel"] for r in indep_rows)
        den_sel_i = sum(r["delta_inj_lnd"] for r in indep_rows)
        num_post_i = sum(r["delta_lnd_postmean"] for r in indep_rows)
        den_post_i = sum(r["delta_inj_post"] for r in indep_rows)
        by_phi[str(phi0)]["absorbed_fraction_point_independent"] = (
            float(num_sel_i / den_sel_i) if abs(den_sel_i) > 1e-12 else None
        )
        by_phi[str(phi0)]["absorbed_fraction_postmean_independent"] = (
            float(num_post_i / den_post_i) if abs(den_post_i) > 1e-12 else None
        )
        # Bounded variants: per-event absorbed fraction clipped to [0, 1]
        # then averaged. The unbounded ensemble sum lets a single
        # host-switch overshoot (delta_sel up to ~47x delta_inj) dominate
        # the numerator; the bounded statistic caps each event at full
        # absorption. Both are reported.
        def _bounded(rows_, num_key, den_key):
            vals = [
                r[num_key] / r[den_key]
                for r in rows_
                if abs(r[den_key]) > 1e-12
            ]
            if not vals:
                return None
            return float(np.mean(np.clip(vals, 0.0, 1.0)))
        by_phi[str(phi0)]["absorbed_fraction_point_bounded"] = _bounded(
            rows, "delta_lnd_sel", "delta_inj_lnd")
        by_phi[str(phi0)]["absorbed_fraction_postmean_bounded"] = _bounded(
            rows, "delta_lnd_postmean", "delta_inj_post")
        by_phi[str(phi0)]["absorbed_fraction_point_bounded_independent"] = _bounded(
            indep_rows, "delta_lnd_sel", "delta_inj_lnd")
        by_phi[str(phi0)]["absorbed_fraction_postmean_bounded_independent"] = _bounded(
            indep_rows, "delta_lnd_postmean", "delta_inj_post")
        by_phi[str(phi0)]["median_z_sel_shift"] = float(
            np.median([r["z_sel"] - r["z_sel_fid"] for r in rows])
        )

    p_mis = [ev["p_misassoc_lower_bound"] for ev in per_event]
    p_mis_indep = [ev["p_misassoc_lower_bound"] for ev in per_event if ev["quality"] == "independent"]
    p_cone_all = [ev["p_cone"] for ev in per_event]
    w_top_all = [ev["w_top"] for ev in per_event]

    def _frame_summary(evs):
        rows = [e["tep_frame_counterfactual"] for e in evs
                if e.get("tep_frame_counterfactual")]
        if not rows:
            return None
        dz = np.array([r["delta_z_sel"] for r in rows])
        return {
            "n": len(rows),
            "frac_host_changed": float(np.mean(
                [r["host_changed"] for r in rows])),
            "median_abs_delta_z_sel": float(np.median(np.abs(dz))),
            "median_delta_lnd_post": float(np.median(
                [r["delta_lnd_post"] for r in rows])),
            "note": ("Selection re-run on the unshifted data with galaxy "
                     "distances referenced through the corpus template "
                     "A(z) (phi0=0.013) instead of LCDM: measures how the "
                     "redshift assignment itself responds to the frame "
                     "choice, on the real candidate lists."),
        }

    summary = {
        "n_events_simulated": len(per_event),
        "n_independent": sum(1 for ev in per_event if ev["quality"] == "independent"),
        "fidelity_check": {
            "n_events_checked": n_fid_checks,
            "max_abs_weight_deviation_vs_stored_posterior": fidelity_max_dw,
        },
        "cone_coverage": {
            "median": float(np.median(p_cone_all)),
            "mean": float(np.mean(p_cone_all)),
            "min": float(np.min(p_cone_all)),
            "max": float(np.max(p_cone_all)),
            "frac_below_10pct": float(np.mean([p < 0.10 for p in p_cone_all])),
            "frac_below_50pct": float(np.mean([p < 0.50 for p in p_cone_all])),
        },
        "w_top": {
            "median": float(np.median(w_top_all)),
            "min": float(np.min(w_top_all)),
            "max": float(np.max(w_top_all)),
        },
        "misassociation_lower_bound": {
            "median_all": float(np.median(p_mis)),
            "median_independent": float(np.median(p_mis_indep)) if p_mis_indep else None,
            "frac_above_50pct_all": float(np.mean([p > 0.5 for p in p_mis])),
            "frac_above_50pct_independent": float(np.mean([p > 0.5 for p in p_mis_indep])) if p_mis_indep else None,
            "frac_above_90pct_independent": float(np.mean([p > 0.9 for p in p_mis_indep])) if p_mis_indep else None,
        },
        "injection_grid_phi0": PHI0_GRID,
        "by_phi0": {str(phi0): by_phi[str(phi0)] for phi0 in PHI0_GRID
                    if str(phi0) in by_phi},
        "canonical_contract": by_phi.get("canonical"),
        "tep_frame_counterfactual": _frame_summary(per_event),
    }

    result = {
        "step": "02b",
        "title": "Host-Association Systematics: Concordance-Bias Injection and Misassociation",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methodology": {
            "description": (
                "Quantifies the LCDM-concordance selection bias of the dark-siren "
                "host association on the real data products. Per event: exact skymap "
                "probability inside the queried cone (p_cone), selected-host posterior "
                "weight (w_top), lower-bound misassociation probability "
                "1 - p_cone*w_top. Per injected corpus-template amplitude phi0 of "
                "A(z)=exp(beta_A phi0 ((1+z)^n -1)): the skymap distance posterior is "
                "shifted per-pixel by A_inj(z_LCDM(distmu)) and the exact step-02 "
                "selection (distance window, posterior ranking, quality gate) is "
                "re-run. Retention=1 means the assigned redshift is unchanged (full "
                "signal survives); retention=0 means the selection fully absorbs the "
                "distortion into a concordant host."
            ),
            "template": "A(z) = exp(beta_A * phi0 * ((1+z)^n - 1)), beta_A=-1, n=1; canonical_contract uses A(z)=1/(1+z)",
            "window": [WINDOW_LO, WINDOW_HI],
            "gate": [GATE_LO, GATE_HI],
            "note": (
                "Misassociation bound ignores catalog incompleteness inside the cone "
                "(can only degrade further). Galaxy lists are the stored step-02 "
                "post-window candidates (fiducial window [0.1,10] x d_L^GW); "
                "injections re-apply the window to the stored list, so for extreme "
                "amplitudes the injected window can request candidates absent from "
                "the stored list (low-distance side for A<1, high-distance side for "
                "A>1), underestimating absorption there. At the canonical amplitude "
                "phi0=0.013 the window edge moves by ~1% and the truncation is "
                "negligible. The skymap sky term is not shifted (sky localization "
                "is cosmology-independent)."
            ),
        },
        "summary": summary,
        "events": per_event,
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"  [DONE] Wrote {OUTPUT}", "SUCCESS")
    print_status(f"  [INFO] Events simulated: {summary['n_events_simulated']} "
                 f"(independent: {summary['n_independent']})", "INFO")
    print_status(f"  [INFO] Fidelity: max |dw| vs stored posterior = {fidelity_max_dw:.2e} "
                 f"over {n_fid_checks} events", "INFO")
    cc = summary["cone_coverage"]
    print_status(f"  [INFO] Cone coverage: median {cc['median']:.3f}, "
                 f"<10%: {cc['frac_below_10pct']:.2f} of events", "INFO")
    ma = summary["misassociation_lower_bound"]
    print_status(f"  [INFO] Misassoc lower bound: median {ma['median_all']:.3f} "
                 f"(independent {ma['median_independent']:.3f})", "INFO")
    for phi0 in INJECTION_GRID:
        row = by_phi.get(str(phi0))
        if not row:
            continue
        rp = row["retention_point"].get("median")
        rp_s = f"{rp:.3f}" if rp is not None else "n/a"
        abs_p = row.get("absorbed_fraction_point_ensemble")
        abs_m = row.get("absorbed_fraction_postmean_ensemble")
        print_status(
            f"  [INFO] injection={phi0}: retention_point med={rp_s} "
            f"absorbed_point={abs_p if abs_p is None else round(abs_p,3)} "
            f"absorbed_post={abs_m if abs_m is None else round(abs_m,3)} "
            f"host_change={row['host_change_fraction']:.2f} "
            f"gate_survival={row['gate_survival_fraction']:.2f}",
            "INFO",
        )


if __name__ == "__main__":
    main()
