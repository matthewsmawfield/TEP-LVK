#!/usr/bin/env python3
"""
step_09s_marginal_likelihood_dark_sirens.py
===========================================
Full-cone dark-siren distance-kernel diagnostic replacing the top-200
truncated pseudo-likelihood of step_09f / step_09r. This is inspired by the
Gray et al. (2020) catalog/out-of-catalog decomposition, but is NOT a
reproduction of the Gray/gwcosmo method: it uses an empirical redshift-only
completeness estimate and bin-normalized cone-galaxy weights rather than the
catalog magnitude-threshold and source-population model in that method.

Three diagnostics are run:
  1. Scrambled-cone null control (10 circular-shift replicas pairing event i's
     skymap with event (i+k)'s galaxy cone) verifying elimination of the
     -27.7 +/- 25.2 noise-exploitation bias found in step_09r.
  2. Distance-kernel sign injections. These overwrite the distance moments in
     real cones but do not inject an explicit host into the galaxy catalog and
     therefore do NOT validate host association or catalog selection.
  3. Real 72-event LVK evaluation comparing canonical TEP Xi(z) = (1+z)^-1
     at H0 = 68.18 against flat LCDM at both H0 = 70.0 and matched H0 = 68.18.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

import step_09r_kernel_consistent_rerank as s09r

OUT = REPO / "results" / "outputs" / "step_09s_marginal_likelihood_dark_sirens.json"

C_KM_S = 299792.458
OM = 0.315
ZMAX_INT = 2.0
ZGRID_INT = np.linspace(1e-4, ZMAX_INT, 1200)


def comoving_volume_dz(z, H0):
    """dV_c/dz per steradian (Mpc^3 / sr) for flat LCDM (or matter-frame static comoving shell)."""
    Ez = np.sqrt(OM * (1.0 + z) ** 3 + (1.0 - OM))
    dc = np.interp(z, s09r.ZGRID, s09r._DC) * (C_KM_S / H0)
    dh = C_KM_S / H0
    return (dc**2) * (dh / Ez)


def estimate_catalog_completeness(all_z_list):
    """Empirical completeness f_comp(z) from the pooled 72-event 5,000-galaxy cones
    relative to a uniform comoving density dV_c/dz / (1+z), normalized to 1 at z <= 0.05."""
    zs = np.concatenate(all_z_list)
    zs = zs[(zs > 1e-4) & (zs < ZMAX_INT)]
    edges = np.linspace(0.0, ZMAX_INT, 81)
    mids = 0.5 * (edges[:-1] + edges[1:])
    counts, _ = np.histogram(zs, bins=edges)
    # Expected relative counts in uniform comoving volume per unit z:
    vol_shell = comoving_volume_dz(mids, 70.0) / (1.0 + mids)
    density = counts / np.maximum(vol_shell, 1e-30)
    # Reference completeness = 1 in low-z volume-complete bins (0.01 < z <= 0.06):
    lowz_mask = (mids >= 0.01) & (mids <= 0.06) & (counts > 10)
    ref_dens = float(np.median(density[lowz_mask])) if np.any(lowz_mask) else float(np.max(density))
    f_raw = np.clip(density / max(ref_dens, 1e-30), 0.0, 1.0)
    # Enforce monotone non-increasing completeness at z > 0.06 (smooth flux-limited roll-off):
    f_mon = f_raw.copy()
    for i in range(1, len(f_mon)):
        if mids[i] > 0.06:
            f_mon[i] = min(f_mon[i], f_mon[i - 1])
    return mids, f_mon


def leave_one_event_out_completeness(loaded, redshifts=(0.1, 0.3, 0.5)):
    """Quantify the in-sample contribution of each event cone to f_comp(z)."""
    if len(loaded) < 2:
        raise ValueError("Leave-one-event-out completeness requires at least two events")
    values = {float(z): [] for z in redshifts}
    all_z = [ev["zs"] for ev in loaded]
    for i in range(len(all_z)):
        mids, f_comp = estimate_catalog_completeness(all_z[:i] + all_z[i + 1:])
        for z in values:
            values[z].append(float(np.interp(z, mids, f_comp)))
    return {
        f"z_{z:g}": {
            "median": float(np.median(v)),
            "p05": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)),
        }
        for z, v in values.items()
    }


def load_all_events_and_skymaps():
    import healpy as hp
    step02 = json.load(open(REPO / "results" / "outputs" / "step_02_independent_redshifts.json"))
    step04 = json.load(open(REPO / "results" / "outputs" / "step_04_compute_dl_tep.json"))
    gwc = json.load(open(REPO / "data" / "raw" / "gwtc_combined" / "gwtc_combined_catalog.json"))
    gw5 = json.load(open(REPO / "data" / "raw" / "gwtc5" / "gwtc5_event_catalog.json"))
    mapping = json.load(open(s09r.MAP_PATH))

    ev_cat = {}
    for src in (gwc.get("events", gwc), gw5.get("events", gw5)):
        items = src.values() if isinstance(src, dict) else src
        for g in items:
            for k in (g.get("commonName"), g.get("event_name"), (g.get("event_name") or "").split("-v")[0]):
                if k and (k not in ev_cat or ev_cat[k].get("chirp_mass_source") is None):
                    ev_cat[k] = g

    ev04 = {}
    for e in step04.get("events", []):
        ev04[e.get("event_name")] = e
        if e.get("commonName"):
            ev04[e["commonName"]] = e

    raw_events = [e for e in step02.get("events", [])
                  if e.get("quality") == "independent" and e.get("dark_galaxies")
                  and e.get("redshift_posterior")]

    loaded = []
    for e in raw_events:
        name = e.get("commonName") or e.get("event_name")
        evn = e.get("event_name")
        gid = mapping.get(name) or mapping.get(evn)
        if gid is None and evn and "-v" in evn:
            gid = mapping.get(evn.split("-v")[0])
        if gid is None:
            continue
        cands = list(s09r.SKYMAP_DIR.glob(f"{gid}*_bayestar.fits*")) or list(s09r.SKYMAP_DIR.glob(f"{gid}*.fits*"))
        if not cands:
            continue
        sky = s09r.read_skymap(cands[0])
        evt4 = ev04.get(name) or ev04.get(evn)
        if evt4 is None:
            continue
        gcat = ev_cat.get(name) or ev_cat.get(name.split("-v")[0]) or {}
        mc_src = gcat.get("chirp_mass_source")
        if mc_src is None and gcat.get("mass_1_source") and gcat.get("mass_2_source"):
            m1, m2 = float(gcat["mass_1_source"]), float(gcat["mass_2_source"])
            mc_src = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
        mc_fallback = mc_src is None
        z_fallback = gcat.get("redshift") is None and not evt4.get("redshift")
        z_cat = gcat.get("redshift") if gcat.get("redshift") is not None else (evt4.get("redshift") or 0.1)
        mc_src = float(mc_src) if mc_src is not None else 25.0
        mc_det = mc_src * (1.0 + float(z_cat))

        gals = e["dark_galaxies"]
        zs = np.array([g.get("redshift") or np.nan for g in gals], dtype=float)
        zerr = np.array([g.get("redshift_err") or 0.0 for g in gals], dtype=float)
        ras = np.array([g.get("ra_deg", 0.0) for g in gals], dtype=float)
        decs = np.array([g.get("dec_deg", 0.0) for g in gals], dtype=float)
        ok = np.isfinite(zs) & (zs > 1e-4) & (zs < ZMAX_INT)
        nside = sky["nside"]
        pix = hp.ang2pix(nside, np.radians(90.0 - decs[ok]), np.radians(ras[ok]))
        valid = sky["valid"][pix] & (sky["prob"][pix] > 0) & np.isfinite(sky["distnorm"][pix]) & (sky["distnorm"][pix] > 0)

        # Sky marginalization for the out-of-catalog completion integral.
        # The target is int dOmega p(Omega) L(z, Omega) over the full skymap. BAYESTAR PROB
        # is normalized to unit mass over the sky, so a Monte Carlo sample of pixels drawn
        # proportional to PROB with UNIFORM weights is an unbiased estimator of that integral.
        # The previous deterministic top-2000-pixel truncation is NOT benign: for poorly
        # localized events the top 2000 of ~1e5-1e6 required pixels capture as little as ~10%
        # of the probability mass, and renormalizing that core subset to unit weight misestimates
        # the distance-moment distribution over the full localization. Common random numbers
        # (one fixed sample per event, reused for every cosmology and every null replica) make
        # the sampling noise cancel in the TEP-minus-LCDM difference.
        v_all = sky["valid"] & (sky["prob"] > 0) & np.isfinite(sky["distnorm"]) & (sky["distnorm"] > 0)
        sel_all = np.where(v_all)[0]
        p_valid = sky["prob"][sel_all]
        p_norm = p_valid / np.sum(p_valid)
        # Cap diagnostic: fraction of total probability mass captured by the top 2000 pixels,
        # and the number of pixels that full 99.9% coverage would actually require.
        ord_p = np.argsort(p_valid)[::-1]
        csum = np.cumsum(p_valid[ord_p])
        cap_frac_2000 = float(csum[min(2000, len(csum)) - 1] / csum[-1])
        n_pix_999 = int(np.searchsorted(csum, 0.999 * csum[-1])) + 1
        # Fixed Monte Carlo sky sample (seeded per event name for ordering-independent reproducibility):
        import zlib
        seed_offset = int(os.environ.get("TEP_SIREN_SKY_MC_SEED_OFFSET", "0"))
        rng_sky = np.random.default_rng(
            (zlib.crc32(name.encode("utf-8")) + seed_offset) & 0x7FFFFFFF
        )
        n_sky_samp = int(os.environ.get("TEP_SIREN_SKY_MC_SAMPLES", "4096"))
        if n_sky_samp < 1:
            raise ValueError("TEP_SIREN_SKY_MC_SAMPLES must be positive")
        samp = rng_sky.choice(len(sel_all), size=n_sky_samp, replace=True, p=p_norm)
        sel_idx = sel_all[samp]
        sky_w = np.full(n_sky_samp, 1.0 / n_sky_samp)

        loaded.append(dict(
            name=name,
            evt4=evt4,
            mc_src=mc_src,
            mc_det=mc_det,
            zs=zs[ok][valid],
            zerr=zerr[ok][valid],
            gal_prob=sky["prob"][pix[valid]],
            gal_mu=sky["distmu"][pix[valid]],
            gal_sig=sky["distsigma"][pix[valid]],
            gal_norm=sky["distnorm"][pix[valid]],
            sky_w=sky_w,
            mc_fallback=mc_fallback,
            z_fallback=z_fallback,
            sky_prob=sky["prob"][sel_idx],
            sky_mu=sky["distmu"][sel_idx],
            sky_sig=sky["distsigma"][sel_idx],
            sky_norm=sky["distnorm"][sel_idx],
            sky_cap_frac_2000=cap_frac_2000,
            sky_n_pix_needed_999=n_pix_999,
            dl_obs=float(evt4["d_L_GR_Mpc"]),
            dl_sig_obs=float(evt4["d_L_GR_Mpc"] * (evt4.get("d_L_frac_uncertainty") or 0.15)),
        ))
    return loaded


def _bayestar_distnorm_analytic(mu, sig):
    """Exact Singer et al. (2016) BAYESTAR normalization [int_0^inf r^2 exp(-(r-mu)^2/(2 sig^2)) dr]^-1
    for synthetic Gaussian distance injections."""
    from scipy.special import erf
    mu = np.asarray(mu, dtype=float)
    sig = np.asarray(sig, dtype=float)
    a = mu / (np.sqrt(2.0) * sig)
    t1 = np.sqrt(0.5 * np.pi) * sig * (mu**2 + sig**2) * (1.0 + erf(a))
    t2 = mu * (sig**2) * np.exp(-(a**2))
    return 1.0 / np.maximum(t1 + t2, 1e-30)


_LGW_CACHE = {}


def event_marginal_logL(ev, dl_func, H0, f_mids, f_mon, gal_override=None, horizon_mode="det_chirp_mass", eps_tep=0.25, is_tep=False):
    """Catalog-completeness-weighted distance-kernel estimator (not exact Gray/gwcosmo)
    with exact pixel-level BAYESTAR DISTNORM likelihood p(r | Omega_i)/r^2 = DISTNORM_i * exp(-(r-mu_i)^2/(2 sig_i^2))
    and per-event chirp-mass-scaled strain horizon d_{H,i} = 1800 Mpc * (M_c / 30 M_sun)^{5/6}:
      - horizon_mode == 'det_chirp_mass': conditions on event i's directly measured detector-frame
        chirp mass M_{c,det,i} (d_{H,i} fixed per event, strictly cosmology-independent).
      - horizon_mode == 'src_chirp_mass': conditions on baseline intrinsic chirp mass M_{c,0,i}
        with redshift-dependent detector mass M_{c,det}(z) = M_{c,0,i}(1+z) in GR vs
        M_{c,0,i}(1+z)^{3*eps - 1} in TEP.
    """
    zs = ev["zs"] if gal_override is None else gal_override["zs"]
    gal_prob = ev["gal_prob"] if gal_override is None else gal_override["gal_prob"]
    gal_mu = ev["gal_mu"] if gal_override is None else gal_override["gal_mu"]
    gal_sig = ev["gal_sig"] if gal_override is None else gal_override["gal_sig"]
    gal_norm = ev["gal_norm"] if gal_override is None else gal_override["gal_norm"]

    # Cosmological prior p_host(z) on ZGRID_INT:
    dVc = comoving_volume_dz(ZGRID_INT, H0)
    p_vol = dVc / (1.0 + ZGRID_INT)
    Z_vol = float(np.trapezoid(p_vol, ZGRID_INT))
    p_host_grid = p_vol / Z_vol  # integrates to 1 over [0, ZMAX_INT]
    f_grid = np.interp(ZGRID_INT, f_mids, f_mon)

    # 1. Out-of-catalog marginal likelihood integral with exact BAYESTAR DISTNORM.
    # The pixel-level sky marginalization L_gw_grid depends only on the event's sky sample
    # and the cosmology, not on the galaxy-cone override, so it is memoized: the null
    # control reuses it across all circular-shift replicas of the same event/cosmology.
    dl_grid = dl_func(ZGRID_INT)
    cache_key = (ev["name"], id(dl_func), id(ev["sky_mu"]))
    cached = _LGW_CACHE.get(cache_key)
    if cached is not None and cached[0] is ev["sky_mu"]:
        L_gw_grid = cached[1]
    else:
        mu_p = ev["sky_mu"][None, :]
        sig_p = ev["sky_sig"][None, :]
        norm_p = ev["sky_norm"][None, :]
        w_p = ev["sky_w"][None, :]
        diff = (dl_grid[:, None] - mu_p) / sig_p
        L_pix = norm_p * np.exp(-0.5 * np.minimum(diff * diff, 700.0))
        L_gw_grid = np.sum(w_p * L_pix, axis=1)
        # Retain the source array alongside the result so Python cannot recycle its
        # id for a later synthetic injection with different distance moments.
        _LGW_CACHE[cache_key] = (ev["sky_mu"], L_gw_grid)
    L_out = float(np.trapezoid((1.0 - f_grid) * p_host_grid * L_gw_grid, ZGRID_INT))

    # 2. In-catalog marginal likelihood (ALL cone galaxies, ZERO top-200 truncation):
    if len(zs) > 0:
        dl_gals = dl_func(zs)
        L_gal = gal_norm * np.exp(-0.5 * np.minimum(((dl_gals - gal_mu) / gal_sig) ** 2, 700.0))
        nb = 40
        z_edges = np.linspace(0.0, ZMAX_INT, nb + 1)
        b_idx = np.clip(np.digitize(zs, z_edges) - 1, 0, nb - 1)
        bin_prior = np.zeros(nb)
        for b in range(nb):
            m = (ZGRID_INT >= z_edges[b]) & (ZGRID_INT < z_edges[b + 1])
            if np.any(m):
                bin_prior[b] = float(np.trapezoid(f_grid[m] * p_host_grid[m], ZGRID_INT[m]))
        L_in = 0.0
        unoccupied_prior = 0.0
        for b in range(nb):
            in_b = (b_idx == b)
            if np.any(in_b) and bin_prior[b] > 0:
                sw = gal_prob[in_b]
                sw_sum = float(np.sum(sw))
                if sw_sum > 0:
                    L_in += bin_prior[b] * float(np.sum((sw / sw_sum) * L_gal[in_b]))
                else:
                    unoccupied_prior += bin_prior[b]
            else:
                unoccupied_prior += bin_prior[b]
        if unoccupied_prior > 0:
            for b in range(nb):
                if not np.any(b_idx == b) and bin_prior[b] > 0:
                    m = (ZGRID_INT >= z_edges[b]) & (ZGRID_INT < z_edges[b + 1])
                    if np.any(m):
                        L_out += float(np.trapezoid(f_grid[m] * p_host_grid[m] * L_gw_grid[m], ZGRID_INT[m]))
    else:
        L_in = 0.0

    # Per-event chirp-mass-scaled detection-selection normalization beta_i(M):
    # SNR scales physically as rho ~ M_{c,det}^{5/6} / d_L^{GW}, anchored to d_{H,ref} = 1800 Mpc at M_{c,ref} = 30 M_sun.
    from scipy.special import erfc
    if horizon_mode == "src_chirp_mass":
        d_H0 = 1800.0 * (ev["mc_src"] / 30.0) ** (5.0 / 6.0)
        z_exp = (5.0 / 6.0) * (3.0 * eps_tep - 1.0) if is_tep else (5.0 / 6.0)
        d_H = d_H0 * (1.0 + ZGRID_INT) ** z_exp
    else:
        d_H = 1800.0 * (ev["mc_det"] / 30.0) ** (5.0 / 6.0)
    p_det = 0.5 * erfc((dl_grid - d_H) / (0.35 * d_H))
    beta_M = float(np.trapezoid(p_det * p_host_grid, ZGRID_INT))

    L_tot = max(L_in + L_out, 1e-300) / max(beta_M, 1e-300)
    return float(-2.0 * np.log(L_tot)), float(L_in / max(L_in + L_out, 1e-300))


def run_synthetic_injection_calibration(loaded, f_mids, f_mon, seed=42):
    """Run a distance-kernel sign smoke test; this is not host-association validation."""
    from scipy.special import erfc
    rng = np.random.default_rng(seed)
    dl_lcdm68 = lambda z: s09r.dl_grid(z, 68.18)
    dl_tep68 = lambda z: s09r.dl_grid(z, 68.18) / (1.0 + np.asarray(z, dtype=float))
    p_vol = comoving_volume_dz(ZGRID_INT, 68.18) / (1.0 + ZGRID_INT)

    results = {}
    for truth_label, truth_fn in (("GR_true", dl_lcdm68), ("TEP_true", dl_tep68)):
        dl_g = truth_fn(ZGRID_INT)
        d_tot = 0.0
        n_used = 0
        for ev in loaded:
            d_H_i = 1800.0 * (ev["mc_det"] / 30.0) ** (5.0 / 6.0)
            p_det = 0.5 * erfc((dl_g - d_H_i) / (0.35 * d_H_i))
            pz_det = p_det * p_vol
            pz_det = pz_det / np.sum(pz_det)
            z_true = float(rng.choice(ZGRID_INT, p=pz_det))
            dl_true = float(truth_fn(z_true))
            sig_inj = 0.15 * dl_true
            dl_meas = max(float(rng.normal(dl_true, sig_inj)), 10.0)
            norm_inj = float(_bayestar_distnorm_analytic(dl_meas, sig_inj))
            mock_ev = dict(ev)
            mock_ev["gal_mu"] = np.full_like(ev["gal_mu"], dl_meas)
            mock_ev["gal_sig"] = np.full_like(ev["gal_sig"], sig_inj)
            mock_ev["gal_norm"] = np.full_like(ev["gal_norm"], norm_inj)
            mock_ev["sky_mu"] = np.full_like(ev["sky_mu"], dl_meas)
            mock_ev["sky_sig"] = np.full_like(ev["sky_sig"], sig_inj)
            mock_ev["sky_norm"] = np.full_like(ev["sky_norm"], norm_inj)
            cL, _ = event_marginal_logL(mock_ev, dl_lcdm68, 68.18, f_mids, f_mon)
            cT, _ = event_marginal_logL(mock_ev, dl_tep68, 68.18, f_mids, f_mon, is_tep=True)
            d_tot += (cT - cL)
            n_used += 1
        results[truth_label] = {
            "n_events": n_used,
            "delta_neg2lnL_TEP_minus_LCDM": float(d_tot),
            "recovers_correct_model": bool((d_tot > 0) if truth_label == "GR_true" else (d_tot < 0)),
        }
    return results


def run_source_frame_horizon_injection_calibration(loaded, f_mids, f_mon, seed=43, eps_tep=0.25):
    """Test source-frame horizon selection with injections generated under each model."""
    from scipy.special import erfc

    rng = np.random.default_rng(seed)
    dl_lcdm68 = lambda z: s09r.dl_grid(z, 68.18)
    dl_tep68 = lambda z: s09r.dl_grid(z, 68.18) / (1.0 + np.asarray(z, dtype=float))
    p_vol = comoving_volume_dz(ZGRID_INT, 68.18) / (1.0 + ZGRID_INT)
    results = {}

    for truth_label, is_tep_truth in (("GR_true", False), ("TEP_true", True)):
        d_tot = 0.0
        for ev in loaded:
            d_h0 = 1800.0 * (ev["mc_src"] / 30.0) ** (5.0 / 6.0)
            z_exp = (5.0 / 6.0) * (3.0 * eps_tep - 1.0) if is_tep_truth else (5.0 / 6.0)
            d_h = d_h0 * (1.0 + ZGRID_INT) ** z_exp
            p_det = 0.5 * erfc((s09r.dl_grid(ZGRID_INT, 68.18) / (
                1.0 + ZGRID_INT if is_tep_truth else 1.0
            ) - d_h) / (0.35 * d_h))
            pz_det = p_det * p_vol
            pz_det = pz_det / np.sum(pz_det)
            z_true = float(rng.choice(ZGRID_INT, p=pz_det))
            dl_true = float((dl_tep68 if is_tep_truth else dl_lcdm68)(z_true))
            sig_inj = 0.15 * dl_true
            dl_meas = max(float(rng.normal(dl_true, sig_inj)), 10.0)
            norm_inj = float(_bayestar_distnorm_analytic(dl_meas, sig_inj))
            mock_ev = dict(ev)
            mock_ev["gal_mu"] = np.full_like(ev["gal_mu"], dl_meas)
            mock_ev["gal_sig"] = np.full_like(ev["gal_sig"], sig_inj)
            mock_ev["gal_norm"] = np.full_like(ev["gal_norm"], norm_inj)
            mock_ev["sky_mu"] = np.full_like(ev["sky_mu"], dl_meas)
            mock_ev["sky_sig"] = np.full_like(ev["sky_sig"], sig_inj)
            mock_ev["sky_norm"] = np.full_like(ev["sky_norm"], norm_inj)
            c_l, _ = event_marginal_logL(
                mock_ev, dl_lcdm68, 68.18, f_mids, f_mon,
                horizon_mode="src_chirp_mass",
            )
            c_t, _ = event_marginal_logL(
                mock_ev, dl_tep68, 68.18, f_mids, f_mon,
                horizon_mode="src_chirp_mass", eps_tep=eps_tep, is_tep=True,
            )
            d_tot += c_t - c_l
        results[truth_label] = {
            "n_events": len(loaded),
            "delta_neg2lnL_TEP_minus_LCDM": float(d_tot),
            "recovers_correct_model": bool((d_tot > 0) if not is_tep_truth else (d_tot < 0)),
            "eps_tep": eps_tep,
        }
    return results


def main():
    loaded = load_all_events_and_skymaps()
    print(f"Loaded {len(loaded)} independent dark-siren events with full cones & BAYESTAR skymaps")
    f_mids, f_mon = estimate_catalog_completeness([ev["zs"] for ev in loaded])

    dl_lcdm70 = s09r.dl_lcdm70
    dl_lcdm68 = lambda z: s09r.dl_grid(z, 68.18)
    dl_tep68 = s09r.dl_tep

    # 1. Real 72-event marginal likelihood evaluation (BOTH H0=70 and matched H0=68.18):
    per_event = []
    tot_L70, tot_L68, tot_T68 = 0.0, 0.0, 0.0
    tot_L68_src25, tot_T68_src25, tot_T68_src0 = 0.0, 0.0, 0.0
    cat_fracs = []
    for ev in loaded:
        cL70, finL = event_marginal_logL(ev, dl_lcdm70, 70.0, f_mids, f_mon)
        cL68, _ = event_marginal_logL(ev, dl_lcdm68, 68.18, f_mids, f_mon)
        cT68, finT = event_marginal_logL(ev, dl_tep68, 68.18, f_mids, f_mon, is_tep=True)
        cL68_s, _ = event_marginal_logL(ev, dl_lcdm68, 68.18, f_mids, f_mon, horizon_mode="src_chirp_mass", is_tep=False)
        cT68_s25, _ = event_marginal_logL(ev, dl_tep68, 68.18, f_mids, f_mon, horizon_mode="src_chirp_mass", eps_tep=0.25, is_tep=True)
        cT68_s0, _ = event_marginal_logL(ev, dl_tep68, 68.18, f_mids, f_mon, horizon_mode="src_chirp_mass", eps_tep=0.0, is_tep=True)
        tot_L70 += cL70
        tot_L68 += cL68
        tot_T68 += cT68
        tot_L68_src25 += cL68_s
        tot_T68_src25 += cT68_s25
        tot_T68_src0 += cT68_s0
        cat_fracs.append(0.5 * (finL + finT))
        per_event.append(dict(
            event=ev["name"],
            mc_det_Msun=round(ev["mc_det"], 4),
            mc_src_cat_Msun=round(ev["mc_src"], 4),
            d_H_det_Mpc=round(1800.0 * (ev["mc_det"] / 30.0) ** (5.0 / 6.0), 2),
            n_cone_valid=int(len(ev["zs"])),
            metadata_fallback_used=bool(ev["mc_fallback"] or ev["z_fallback"]),
            neg2lnL_lcdm70=cL70,
            neg2lnL_lcdm68=cL68,
            neg2lnL_tep68=cT68,
            delta_vs_lcdm70=cT68 - cL70,
            delta_vs_lcdm68=cT68 - cL68,
            delta_src_chirp_eps0p25=cT68_s25 - cL68_s,
            delta_src_chirp_eps0p0=cT68_s0 - cL68_s,
            in_catalog_fraction=float(0.5 * (finL + finT)),
            sky_prob_mass_captured_top2000=ev["sky_cap_frac_2000"],
            sky_n_pix_needed_999=int(ev["sky_n_pix_needed_999"]),
        ))

    # 2. Geometry-preserving scrambled-cone null control (30 circular shifts):
    # keep each target event's actual candidate-galaxy angular positions, sky weights,
    # and per-pixel BAYESTAR distance moments fixed; replace only its candidate redshifts
    # with a resampled redshift list from a circularly shifted donor cone. This preserves
    # the target's exact sky-localization/candidate geometry and the donor's empirical
    # redshift distribution, while destroying the event-specific redshift-to-sky pairing.
    # It evaluates each reassigned redshift through the target pixel's actual distance
    # moments, unlike the former median-moment/uniform-weight null.
    shifts = [3, 7, 11, 17, 23, 29, 37, 43, 53, 61,
              2, 5, 13, 19, 31, 41, 47, 59, 67, 71,
              1, 8, 15, 22, 33, 40, 49, 55, 63, 70]
    null_deltas = []
    n_ev = len(loaded)
    for sh in shifts:
        rng_null = np.random.default_rng(5000 + sh)
        d_sh = 0.0
        for i, ev in enumerate(loaded):
            donor = loaded[(i + sh) % n_ev]
            n_t = len(ev["zs"])
            n_d = len(donor["zs"])
            if n_t == 0 or n_d == 0:
                continue
            # Permute without replacement when cone sizes match; otherwise resample
            # donor redshifts with replacement to retain the target event's geometry.
            if n_d == n_t:
                z_scrambled = donor["zs"][rng_null.permutation(n_d)]
            else:
                z_scrambled = rng_null.choice(donor["zs"], size=n_t, replace=True)
            ov = dict(
                zs=z_scrambled,
                gal_prob=ev["gal_prob"],
                gal_mu=ev["gal_mu"],
                gal_sig=ev["gal_sig"],
                gal_norm=ev["gal_norm"],
            )
            cL, _ = event_marginal_logL(ev, dl_lcdm68, 68.18, f_mids, f_mon, gal_override=ov)
            cT, _ = event_marginal_logL(ev, dl_tep68, 68.18, f_mids, f_mon, gal_override=ov, is_tep=True)
            d_sh += (cT - cL)
        null_deltas.append(float(d_sh))

    null_mean = float(np.mean(null_deltas))
    null_std = float(np.std(null_deltas, ddof=1))

    # 3. Synthetic injection recovery:
    inj = run_synthetic_injection_calibration(loaded, f_mids, f_mon)
    inj_src_horizon = run_source_frame_horizon_injection_calibration(loaded, f_mids, f_mon)

    summary = {
        "n_events": len(per_event),
        "estimator_scope": (
            "Full-cone distance-kernel diagnostic inspired by the Gray et al. (2020) "
            "in-catalog/out-of-catalog decomposition; not an exact Gray/gwcosmo reproduction"
        ),
        "catalog_completeness_method": (
            "Empirical redshift-only density proxy estimated from the same event cones; "
            "leave-one-event-out sensitivity is reported but no external absolute "
            "magnitude-selection calibration is applied"
        ),
        "host_redshift_prior": (
            "dVc/dz/(1+z) using flat-LCDM E(z), shared by both distance kernels; "
            "not yet derived from a TEP-native spatial population model"
        ),
        "synthetic_injection_scope": (
            "Distance-kernel sign smoke test only: no explicit injected host is added "
            "to the candidate galaxy catalog, so these injections do not validate "
            "host association, catalog completeness, or selection recovery"
        ),
        "host_association_injection_validated": False,
        "n_metadata_fallback_events": int(sum(1 for ev in loaded if ev["mc_fallback"] or ev["z_fallback"])),
        "mean_in_catalog_weight_fraction": float(np.mean(cat_fracs)),
        "sky_marginalization_method": (
            f"monte_carlo_{len(loaded[0]['sky_w'])}_samples_per_event_proportional_to_pixel_probability_common_random_numbers"
        ),
        "sky_prob_mass_captured_top2000_mean": float(np.mean([ev["sky_cap_frac_2000"] for ev in loaded])),
        "sky_prob_mass_captured_top2000_min": float(np.min([ev["sky_cap_frac_2000"] for ev in loaded])),
        "sky_n_pix_needed_999_median": float(np.median([ev["sky_n_pix_needed_999"] for ev in loaded])),
        "sky_n_pix_needed_999_max": int(np.max([ev["sky_n_pix_needed_999"] for ev in loaded])),
        "completeness_at_z0p1": float(np.interp(0.1, f_mids, f_mon)),
        "completeness_at_z0p3": float(np.interp(0.3, f_mids, f_mon)),
        "completeness_at_z0p5": float(np.interp(0.5, f_mids, f_mon)),
        "leave_one_event_out_completeness": leave_one_event_out_completeness(loaded),
        "neg2lnL_lcdm_H70": float(tot_L70),
        "neg2lnL_lcdm_H68p18": float(tot_L68),
        "neg2lnL_tep_H68p18": float(tot_T68),
        "delta_TEP68_minus_LCDM70": float(tot_T68 - tot_L70),
        "delta_TEP68_minus_LCDM68": float(tot_T68 - tot_L68),
        "tep_preferred_n_vs_lcdm70": sum(1 for p in per_event if p["delta_vs_lcdm70"] < 0),
        "tep_preferred_n_vs_lcdm68": sum(1 for p in per_event if p["delta_vs_lcdm68"] < 0),
        "joint_src_chirp_horizon_sensitivity": {
            "delta_TEP_minus_LCDM_eps0p25": float(tot_T68_src25 - tot_L68_src25),
            "tep_preferred_n_eps0p25": sum(1 for p in per_event if p["delta_src_chirp_eps0p25"] < 0),
            "delta_TEP_minus_LCDM_eps0p0": float(tot_T68_src0 - tot_L68_src25),
            "tep_preferred_n_eps0p0": sum(1 for p in per_event if p["delta_src_chirp_eps0p0"] < 0),
        },
        "scrambled_cone_null": {
            "n_shifts": len(shifts),
            "deltas": null_deltas,
            "mean": null_mean,
            "std": null_std,
            "real_minus_null_catalog_association": float((tot_T68 - tot_L68) - null_mean),
            "real_minus_null_z_score": float(((tot_T68 - tot_L68) - null_mean) / max(null_std, 1e-12)),
            "step09r_old_bias_mean": -27.7,
        },
        "synthetic_injection_calibration": inj,
        "source_frame_horizon_injection_calibration": inj_src_horizon,
    }
    out = {
        "step": "step_09s_marginal_likelihood_dark_sirens",
        "summary": summary,
        "per_event": per_event,
        "provenance": {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
