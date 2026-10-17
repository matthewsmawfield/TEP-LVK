#!/usr/bin/env python3
"""
TEP-LVK Step 07f — Per-Galaxy Hypothesis-Consistent Siren Likelihood

The primary matched filter (step_07b) and the model-grid fits (step_06b,
step_09f) evaluate hypotheses on top of a host-galaxy posterior whose
distance-consistency term was itself computed under the fiducial Lambda-CDM
distance map.  Under a genuinely non-Lambda-CDM distance relation the true
host is systematically down-weighted, so those tests carry a hypothesis-
dependent selection bias.

This step removes that bias entirely.  For every host-galaxy candidate in
an event's stored catalog it recovers the per-pixel skymap distance
posterior (distmu, distsigma, distnorm) directly from the cached
BAYESTAR maps and evaluates

    L_e(M; H0) = sum_g  p_sky[g] * DISTNORM[g] * exp(-x_g^2/2),
    x_g = (d_M(z_g; H0) - distmu[g]) / distsigma[g]

which is the proper posterior/prior likelihood ratio: the BAYESTAR
conditional distance posterior is DISTNORM * d^2 * exp(-x^2/2) under a
uniform-volume d^2 PE prior, so the d^2 cancels exactly.

where d_M is the model's GW-frame luminosity-distance map:

    Lambda-CDM :  d_M = d_L^LCDM(z; H0)
    TEP (amp a):  d_M = d_L^LCDM(z; H0) * (1+z)^(-a)

so a = 0 is Lambda-CDM and a = 1 is the canonical contract
Xi = d_L^GW/d_L^EM = 1/(1+z) (step_11).  The galaxy pool is the full
stored in-region candidate catalog (GLADE+ union DESI DR1 after
step_02c), capped by sky weight; only the sky probability weight
enters, which is model-independent, so no circular distance term is
used anywhere in this statistic.

Null calibration is embedded: within each event the redshift-to-
(distmu, distsigma) correspondence is destroyed by permutation, keeping the
catalog geometry fixed.  This separates genuine distance-map information
from the catalog-density artifact, which generically biases a_hat positive
(incomplete catalogs systematically reward shrinking model distances).

Outputs
-------
results/outputs/step_07f_per_galaxy_likelihood.json
"""

import json
import math
import sys
import time
import glob
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_07f_per_galaxy_likelihood.json"
STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"
STEP02_OUTPUT = RESULTS_DIR / "step_02_independent_redshifts.json"
SKYMAP_MAPPING = PROJECT_ROOT / "data" / "raw" / "skymap_event_mapping.json"

# Profile H0 on a wide grid; earlier runs pinned the lower edge at 40
# (the catalog-incompleteness/H0 degeneracy), so the floor is extended.
H0_GRID = np.linspace(25.0, 120.0, 96)
# Amplitude scan: a=0 is LCDM, a=1 is the canonical contract Xi=1/(1+z).
# Headroom past a=2 keeps grid-edge solutions distinguishable from
# interior minima.
A_GRID = np.linspace(-1.5, 3.0, 91)
N_SHUFFLE = 50
SHUFFLE_SEED = 11
# Candidate cap per event for the full-catalog pools (keeps the null
# calibration tractable; brightest+nearest retained is not safe since it
# is ΛCDM-flavoured, so the cap is applied by sky-weight).
MAX_POOL_GALS = 2500


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def _skymap_for_event(evname, mapping, cache):
    from scripts import dark_siren as ds

    sid = mapping.get(evname) or mapping.get(evname.split("-v")[0])
    if not sid:
        return None
    for pat in (f"data/raw/skymaps/{sid}*", f"data/skymaps/{sid}*"):
        files = glob.glob(str(PROJECT_ROOT / pat))
        if files:
            if files[0] not in cache:
                cache[files[0]] = ds.read_skymap(files[0])
            return cache[files[0]]
    return None


def _galaxy_pool(evt, sm, full_galaxies=None):
    """Union of distance-ranked and sky-ranked posterior samples, keyed by
    galaxy name, each with (z, p_sky, distmu, distsigma) at its own pixel.
    When `full_galaxies` (the stored dark_galaxies candidate list) is
    available, the whole in-region catalog is used instead of the capped
    posterior samples; entries are still keyed by name."""
    import healpy as hp

    nside = sm["nside"]
    prob = sm["prob"]
    mu = sm["distmu"]
    sg = sm["distsigma"]

    def _add(pool, name, z, ra, dec):
        if not z or z <= 0:
            return
        if name is None:
            name = f"g_{ra:.4f}_{dec:.4f}"
        if name in pool:
            return
        theta = np.radians(90.0 - dec)
        phi = np.radians(ra)
        pix = hp.ang2pix(nside, theta, phi)
        dn = sm["distnorm"][pix]
        if (
            prob[pix] <= 0
            or not np.isfinite(mu[pix])
            or not np.isfinite(sg[pix])
            or sg[pix] <= 0
            or not np.isfinite(dn)
            or dn <= 0
        ):
            return
        pool[name] = (float(z), float(prob[pix]),
                      float(mu[pix]), float(sg[pix]), float(dn),
                      float(ra), float(dec))

    pool = {}
    if full_galaxies:
        for g in full_galaxies:
            ra = g.get("ra_deg")
            dec = g.get("dec_deg")
            if ra is None or dec is None:
                continue
            _add(pool, g.get("name"), g.get("redshift"), ra, dec)
    if len(pool) < 3:
        for key in ("redshift_posterior", "redshift_posterior_sky"):
            for s in evt.get(key) or []:
                _add(pool, s.get("name"), s.get("redshift"),
                     s.get("ra_deg"), s.get("dec_deg"))
    # Cap by sky weight (model-independent) to keep null calibration cheap.
    if len(pool) > MAX_POOL_GALS:
        keep = sorted(pool.items(), key=lambda kv: -kv[1][1])[:MAX_POOL_GALS]
        pool = dict(keep)
    return pool


def _pool_arrays(pool):
    from scripts import dark_siren as ds
    from core.cosmology import luminosity_distance_lcdm
    zs = np.array([g[0] for g in pool.values()])
    ps = np.array([g[1] for g in pool.values()])
    mus = np.array([g[2] for g in pool.values()])
    sgs = np.array([g[3] for g in pool.values()])
    dns = np.array([g[4] for g in pool.values()])
    dl70 = ds.dl_lut(
        zs, lambda z: luminosity_distance_lcdm(z, 70.0))
    ras = np.array([g[5] for g in pool.values()])
    decs = np.array([g[6] for g in pool.values()])
    return zs, ps, mus, sgs, dns, dl70, ras, decs


def _decoy_arrays(pool, sm, d_ra=90.0):
    """
    Off-region decoy control: keep the event's candidate redshifts but
    re-evaluate the skymap distance kernel at sky positions rotated by
    d_ra in RA (outside the credible region).  A distance-map signal must
    vanish off-region; a catalog-geometry artifact does not.
    """
    import healpy as hp
    from scripts import dark_siren as ds
    from core.cosmology import luminosity_distance_lcdm
    zs = np.array([g[0] for g in pool.values()])
    ras = np.array([g[5] for g in pool.values()])
    decs = np.array([g[6] for g in pool.values()])
    pix = hp.ang2pix(sm["nside"], np.radians(90.0 - decs),
                     np.radians((ras + d_ra) % 360.0))
    mu = sm["distmu"][pix]
    sg = sm["distsigma"][pix]
    dn = sm["distnorm"][pix]
    ok = np.isfinite(mu) & (sg > 0) & np.isfinite(sg) & (dn > 0)
    ones = np.ones(len(zs))
    dl70 = ds.dl_lut(
        zs, lambda z: luminosity_distance_lcdm(z, 70.0))
    # (z, p_sky=uniform, mu, sigma, dn, dl70) at rotated pixels
    return (zs[ok], ones[ok], mu[ok], sg[ok], dn[ok], dl70[ok])


def _event_chi2_grid(arrays, amp, idx=None, kernel="dn"):
    """chi2_e(a; H0) over H0_GRID, vectorized across H0.

    kernel selects the per-galaxy weight:
      'dn'  : p_sky * DISTNORM * exp(-x^2/2) — the proper posterior/prior
              likelihood ratio, since the BAYESTAR pixel posterior is
              DISTNORM * d^2 * exp(-x^2/2) and the PE prior is d^2
              (ligo.skymap conditional_pdf ansatz).
      'raw' : p_sky * N(d; mu, sigma) — posterior density without the
              DISTNORM factor (complete-catalog approximation).
      'd2'  : raw additionally divided by d_M^2 — double-removes the
              prior; kept only as a systematic diagnostic."""
    zs, ps, mus, sgs, dns, dl70 = arrays[:6]
    if idx is not None:
        zs = zs[idx]
        dl70 = dl70[idx]
    fac = np.power(1.0 + zs, -amp)            # (g,)
    dm = (dl70[None, :] * (70.0 / H0_GRID[:, None])
          * fac[None, :])                      # (h0, g)
    x = (dm - mus[None, :]) / sgs[None, :]
    if kernel == "dn":
        kern = ps[None, :] * dns[None, :] * np.exp(-0.5 * x * x)
    elif kernel == "d2":
        kern = (ps[None, :] * np.exp(-0.5 * x * x)
                / (sgs[None, :] * math.sqrt(2.0 * math.pi))
                / np.maximum(dm * dm, 1.0))
    else:
        kern = (ps[None, :] * np.exp(-0.5 * x * x)
                / (sgs[None, :] * math.sqrt(2.0 * math.pi)))
    L = kern.sum(axis=1)                       # (h0,)
    with np.errstate(divide="ignore"):
        return np.where(L > 0, -2.0 * np.log(L), 1e9)


def _global_chi2(pools_arrays, amp, shuffle_idx=None, kernel="dn"):
    G = np.zeros(len(H0_GRID))
    for pi, arrs in enumerate(pools_arrays):
        idx = shuffle_idx[pi] if shuffle_idx is not None else None
        G += _event_chi2_grid(arrs, amp, idx, kernel)
    return float(G.min())


def _per_event_delta(arrays, idx=None, kernel="dn"):
    """Per-event min-over-H0 chi2 difference chi2(a=0) - chi2(a=1)."""
    return float(np.min(_event_chi2_grid(arrays, 0.0, idx, kernel))
                 - np.min(_event_chi2_grid(arrays, 1.0, idx, kernel)))


def main():
    print_status("[STEP 07f] Per-galaxy hypothesis-consistent likelihood...",
                 "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)
    mapping = load_json_safe(SKYMAP_MAPPING) or {}
    step02 = load_json_safe(STEP02_OUTPUT) or {}
    full_pools = {
        e.get("event_name"): e.get("dark_galaxies")
        for e in step02.get("events", [])
    }

    events = [
        e for e in tep_dl_data.get("events", [])
        if e.get("quality") == "independent"
        and (e.get("redshift_posterior") or e.get("redshift_posterior_sky")
             or full_pools.get(e.get("event_name")))
    ]
    print_status(f"  [INFO] {len(events)} independent events with host "
                 "posteriors", "INFO")

    cache = {}
    pools_arrays = []
    pool_meta = []
    pool_objs = []
    pool_events = []
    skipped = []
    for evt in events:
        sm = _skymap_for_event(evt["event_name"], mapping, cache)
        if sm is None:
            skipped.append({"event": evt["event_name"],
                            "reason": "no skymap"})
            continue
        pool = _galaxy_pool(evt, sm,
                            full_galaxies=full_pools.get(evt["event_name"]))
        if len(pool) < 3:
            skipped.append({"event": evt["event_name"],
                            "reason": "too few valid candidates",
                            "n_pool": len(pool)})
            continue
        pools_arrays.append(_pool_arrays(pool))
        pool_objs.append(pool)
        pool_events.append(evt)
        pool_meta.append({"event_name": evt["event_name"],
                          "z_eff": float(np.mean([g[0] for g in
                                                  pool.values()])),
                          "n_candidates": len(pool)})

    n_used = len(pools_arrays)
    print_status(f"  [INFO] usable pools: {n_used}; skipped: {len(skipped)}",
                 "INFO")

    # ---- observed amplitude scan, global-H0 profiling ----
    # Kernel variants: 'dn' is the proper posterior/prior likelihood
    # ratio under the BAYESTAR ansatz p(d|pix) = DISTNORM * d^2 *
    # exp(-x^2/2); 'raw' omits DISTNORM; 'd2' double-removes the prior.
    KERNEL_VARIANTS = ("dn", "raw", "d2")
    scans = {}
    for label in KERNEL_VARIANTS:
        scans[label] = np.array(
            [_global_chi2(pools_arrays, a, kernel=label) for a in A_GRID])

    chi2_amp = scans["dn"]
    i_best = int(np.argmin(chi2_amp))
    i_lcdm = int(np.argmin(np.abs(A_GRID)))
    i_canon = int(np.argmin(np.abs(A_GRID - 1.0)))
    a_hat = float(A_GRID[i_best])
    dchi2_canonical = float(chi2_amp[i_lcdm] - chi2_amp[i_canon])
    dchi2_best_vs_lcdm = float(chi2_amp[i_lcdm] - chi2_amp[i_best])

    variant_summary = {}
    for label, prof in scans.items():
        ib = int(np.argmin(prof))
        variant_summary[label] = {
            "a_hat": float(A_GRID[ib]),
            "dchi2_canonical_vs_lcdm": float(prof[i_lcdm] - prof[i_canon]),
            "dchi2_best_vs_lcdm": float(prof[i_lcdm] - prof[ib]),
        }

    # ---- off-region decoy control ----
    # The same candidate redshifts scored against the skymap distance
    # kernel at rotated positions (outside the credible region).  If decoys
    # reproduce the observed preference, the depth measures catalog x
    # skymap geometry, not distance-map information.  Multiple RA
    # rotations give a decoy distribution rather than a single draw.
    print_status("  [INFO] Decoy control: off-region rotated pools...",
                 "INFO")
    DECOY_SHIFTS = (60.0, 120.0, 180.0, 240.0)
    decoy_profiles = []
    for d_ra in DECOY_SHIFTS:
        decoy_arrays = []
        for evt, pool in zip(pool_events, pool_objs):
            sm = _skymap_for_event(evt["event_name"], mapping, cache)
            decoy_arrays.append(_decoy_arrays(pool, sm, d_ra=d_ra))
        decoy_profiles.append(np.array(
            [_global_chi2(decoy_arrays, a, kernel="dn") for a in A_GRID]))
    decoy = {
        "d_ra_deg_list": list(DECOY_SHIFTS),
        "note": ("same candidate redshifts scored at rotated (off-region) "
                 "pixels with uniform sky weight; probes catalog x skymap "
                 "geometry"),
        "realizations": [
            {
                "d_ra_deg": float(d_ra),
                "dchi2_canonical_vs_lcdm": float(prof[i_lcdm]
                                               - prof[i_canon]),
                "dchi2_best_vs_lcdm": float(prof[i_lcdm] - prof.min()),
                "a_hat": float(A_GRID[int(np.argmin(prof))]),
            }
            for d_ra, prof in zip(DECOY_SHIFTS, decoy_profiles)
        ],
    }
    decoy["dchi2_canonical_vs_lcdm_median"] = float(np.median(
        [r["dchi2_canonical_vs_lcdm"] for r in decoy["realizations"]]))
    decoy["dchi2_best_vs_lcdm_median"] = float(np.median(
        [r["dchi2_best_vs_lcdm"] for r in decoy["realizations"]]))

    # ---- z-tracking diagnostic ----
    # Does the catalog's in-region z distribution actually track the event
    # distance?  Regress the pool mean-z against the z implied by the
    # mean distmu over the same pixels (model-independent anchor).
    from scripts import dark_siren as _ds
    from core.cosmology import luminosity_distance_lcdm as _dlF
    _zg = np.linspace(1e-4, 3.0, 4096)
    _dg = _ds.dl_lut(_zg, lambda z: _dlF(z, 70.0))
    zc, zm = [], []
    for arrs in pools_arrays:
        zc.append(float(np.mean(arrs[0])))
        zm.append(float(np.mean(
            np.interp(arrs[2], _dg, _zg, left=np.nan, right=np.nan))))
    zm = np.array(zm)
    zc = np.array(zc)
    okz = np.isfinite(zm) & np.isfinite(zc)
    if okz.sum() > 5:
        slope, intercept = np.polyfit(zm[okz], zc[okz], 1)
        z_track = {
            "slope_catZ_vs_skymapZ": float(slope),
            "intercept": float(intercept),
            "corr": float(np.corrcoef(zm[okz], zc[okz])[0, 1]),
            "note": ("slope << 1 means the in-region catalog z marginal "
                     "does not track event distance (regression to the "
                     "catalog mean) — the dominant artifact channel for "
                     "catalog-based siren estimators"),
        }
    else:
        z_track = None

    # ---- null calibration: destroy z <-> (distmu, distsigma) pairing ----
    print_status(f"  [INFO] Null calibration: {N_SHUFFLE} within-event "
                 "redshift permutations...", "INFO")
    rng = np.random.default_rng(SHUFFLE_SEED)
    null_depth = []
    null_ahat = []
    null_rho = []
    zeffs = np.array([m["z_eff"] for m in pool_meta])
    from scipy.stats import spearmanr
    dc_obs = np.array([_per_event_delta(a, kernel="dn") for a in pools_arrays])
    rho_obs, rho_p_obs = spearmanr(zeffs, dc_obs)

    for i in range(N_SHUFFLE):
        si = [rng.permutation(len(p[0])) for p in pools_arrays]
        c = np.array([_global_chi2(pools_arrays, a, si, kernel="dn")
                      for a in A_GRID])
        null_depth.append(float(c[i_lcdm] - c.min()))
        null_ahat.append(float(A_GRID[int(np.argmin(c))]))
        dc_s = np.array([_per_event_delta(p, si[j], kernel="dn")
                         for j, p in enumerate(pools_arrays)])
        null_rho.append(float(spearmanr(zeffs, dc_s)[0]))
        if (i + 1) % 10 == 0:
            print_status(f"    shuffle {i+1}/{N_SHUFFLE} done", "INFO")

    null_depth = np.array(null_depth)
    null_ahat = np.array(null_ahat)
    null_rho = np.array(null_rho)
    p_depth = float(max(np.mean(null_depth >= dchi2_best_vs_lcdm),
                        1.0 / N_SHUFFLE))
    p_rho = float(max(np.mean(null_rho >= rho_obs), 1.0 / N_SHUFFLE))

    # ---- discriminating-candidate subset ----
    # Restrict each event's pool to galaxies whose pixel distance
    # posterior can actually separate a=0 from a=1 at that event's own
    # a=0-profiled H0: |d_L(z;H0e) - d_L(z;H0e)/(1+z)| > sigma_pix.
    # Tests whether any subset of the catalog retains model
    # discriminating power; calibrated by the same within-event
    # z<->pixel permutation null applied to the selected pools.
    print_status("  [INFO] Discriminating-candidate subset...", "INFO")
    disc_arrays = []
    disc_n = []
    for arrs in pools_arrays:
        zs, ps, mus, sgs, dns, dl70 = arrs[:6]
        g0 = _event_chi2_grid(arrs, 0.0, kernel="dn")
        h0e = float(H0_GRID[int(np.argmin(g0))])
        d0 = dl70 * (70.0 / h0e)
        d1 = d0 * np.power(1.0 + zs, -1.0)
        keep = np.abs(d0 - d1) > sgs
        if keep.sum() >= 5:
            disc_arrays.append((zs[keep], ps[keep], mus[keep],
                                sgs[keep], dns[keep], dl70[keep]))
            disc_n.append(int(keep.sum()))
    if len(disc_arrays) >= 3:
        prof_d = np.array([_global_chi2(disc_arrays, a, kernel="dn")
                           for a in A_GRID])
        d_obs = float(prof_d[i_lcdm] - prof_d[i_canon])
        rng_d = np.random.default_rng(77)
        nd = []
        for _ in range(30):
            si = [rng_d.permutation(len(p[0])) for p in disc_arrays]
            c = np.array([_global_chi2(disc_arrays, a, si, kernel="dn")
                          for a in A_GRID])
            nd.append(float(c[i_lcdm] - c[i_canon]))
        nd = np.array(nd)
        disc = {
            "n_events": len(disc_arrays),
            "n_candidates_median": float(np.median(disc_n)),
            "selection": ("per-event: |d_L(z;H0e) - d_L(z;H0e)*(1+z)^-1| "
                          "> distsigma at the event's a=0-profiled H0"),
            "dchi2_canonical_vs_lcdm": d_obs,
            "dchi2_best_vs_lcdm": float(prof_d[i_lcdm] - prof_d.min()),
            "a_hat": float(A_GRID[int(np.argmin(prof_d))]),
            "null_dchi2_canonical_median": float(np.median(nd)),
            "null_dchi2_canonical_p": float(
                max(np.mean(nd >= d_obs), 1.0 / 30.0)),
            "n_null": 30,
        }
    else:
        disc = None

    # ---- subsets: catalog completeness is best at low z ----
    subsets = {}
    for label, cond in (("z_lt_0.2", lambda z: z < 0.2),
                        ("z_lt_0.3", lambda z: z < 0.3),
                        ("z_ge_0.3", lambda z: z >= 0.3)):
        sub = [p for p, m in zip(pools_arrays, pool_meta)
               if cond(m["z_eff"])]
        if len(sub) < 5:
            continue
        c0 = _global_chi2(sub, 0.0, kernel="dn")
        c1 = _global_chi2(sub, 1.0, kernel="dn")
        cb = min(_global_chi2(sub, a, kernel="dn") for a in A_GRID)
        subsets[label] = {"n": len(sub),
                          "dchi2_canonical_vs_lcdm": float(c0 - c1),
                          "dchi2_best_vs_lcdm": float(c0 - cb)}

    per_event = []
    for m, arrs in zip(pool_meta, pools_arrays):
        per_event.append({
            **m,
            "delta_chi2_canonical_vs_lcdm": _per_event_delta(arrs, kernel="dn"),
        })

    print_status(f"  [INFO] a_hat={a_hat:+.2f}; "
                 f"Delta chi2(a=1 vs a=0)={dchi2_canonical:+.2f}; "
                 f"Delta chi2(a_hat vs a=0)={dchi2_best_vs_lcdm:+.2f}",
                 "INFO")
    print_status(f"  [INFO] null depth exceedance p={p_depth:.3f}; "
                 f"null a_hat median={float(np.median(null_ahat)):+.2f} "
                 "(catalog-density bias); "
                 f"rho_obs={rho_obs:+.3f} vs null median "
                 f"{float(np.median(null_rho)):+.3f} (p={p_rho:.3f})",
                 "INFO")

    result = {
        "step": "07f",
        "title": "Per-Galaxy Hypothesis-Consistent Siren Likelihood",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methodology": {
            "likelihood": ("L_e(M;H0) = sum_g p_sky[g] * "
                           "N(d_M(z_g;H0); distmu[g], distsigma[g])"),
            "model_family": "d_M = d_L^LCDM(z;H0) * (1+z)^(-a)",
            "a_meanings": {"a0": "Lambda-CDM",
                           "a1": "canonical contract Xi=1/(1+z)"},
            "circularity": ("None: only the model-independent sky weight "
                            "p_sky[g] enters; the skymap distance posterior "
                            "distmu/distsigma is the measured quantity, not "
                            "a fiducial-cosmology prior."),
            "galaxy_pool": ("full stored in-region candidate catalog "
                            "(dark_galaxies, incl. DESI supplement after "
                            "step_02c), capped at MAX_POOL_GALS by sky "
                            "weight; falls back to posterior union"),
            "limitations": [
                ("Catalog-incompleteness model not included; the "
                 "within-event z-shuffle shows this biases a_hat positive "
                 "(null median a_hat is positive), so a_hat is diagnostic "
                 "of direction, not a measurement of amplitude."),
                ("The kernel normalization is systematic-dominant: "
                 "see prior_normalization_variants for the dn/raw/d2 "
                 "spread across plausible kernels."),
                ("Decoy control: off-region pools reproduce the observed "
                 "preference (see decoy_control) — at DESI-level catalog "
                 "density the mixture statistic saturates and measures "
                 "catalog x skymap geometry rather than the distance map; "
                 "the within-event null and decoy depth must both be "
                 "reported with any depth claim."),
                ("catalog_z_tracking quantifies how poorly the in-region "
                 "catalog z-marginal tracks the measured distance — the "
                 "regression-to-mean bias that mimics a canonical-sign "
                 "residual slope in z_eff-based estimators."),
            ],
        },
        "n_events_used": n_used,
        "n_events_skipped": len(skipped),
        "skipped": skipped,
        "amplitude_grid": [float(a) for a in A_GRID],
        "chi2_profile_over_h0": [float(c) for c in chi2_amp],
        "prior_normalization_variants": {
            "primary": "dn",
            "description": (
                "'dn' uses the BAYESTAR ansatz likelihood kernel "
                "p_sky*DISTNORM*exp(-x^2/2) (posterior/prior ratio, "
                "p(d|pix)=DISTNORM*d^2*exp(-x^2/2)); 'raw' omits "
                "DISTNORM; 'd2' double-removes the d^2 prior"),
            "results": variant_summary,
        },
        "a_hat": a_hat,
        "delta_chi2_canonical_vs_lcdm": dchi2_canonical,
        "delta_chi2_best_vs_lcdm": dchi2_best_vs_lcdm,
        "null_calibration": {
            "n_shuffles": N_SHUFFLE,
            "statistic": ("within-event permutation of the z-to-(distmu,"
                          "distsigma) correspondence, global-H0 profile"),
            "p_value_depth": p_depth,
            "null_depth_median": float(np.median(null_depth)),
            "null_depth_max": float(null_depth.max()),
            "null_ahat_median": float(np.median(null_ahat)),
            "observed_spearman_rho_dchi2_z": float(rho_obs),
            "observed_spearman_p": float(rho_p_obs),
            "null_spearman_rho_median": float(np.median(null_rho)),
            "null_spearman_rho_95": float(np.percentile(null_rho, 95)),
            "p_value_rho": p_rho,
            "interpretation": (
                "The preference depth exceeding the null (p_depth) is the "
                "meaningful statistic: the z-distance correspondence "
                "carries information. The amplitude LOCATION (a_hat) and "
                "the per-event chi2-vs-z correlation are artifact-prone: "
                "incomplete catalogs reward positive amplitudes even under "
                "the null."),
        },
        "decoy_control": decoy,
        "discriminating_subset": disc,
        "catalog_z_tracking": z_track,
        "subsets": subsets,
        "per_event": per_event,
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 07f] Complete. Output: {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_07f_per_galaxy_likelihood",
                       log_dir / "step_07f_per_galaxy_likelihood.log")
    set_step_logger(logger)
    main()
