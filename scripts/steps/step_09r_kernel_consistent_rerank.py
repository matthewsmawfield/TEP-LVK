#!/usr/bin/env python3
"""
Step 09r: kernel-consistent host re-ranking control.

The genuine-reweighting test in step_09f compares kernels on candidate pools
that were pre-selected as the top-200 by LCDM-ranked association weight
(issues.md #147).  This step re-runs the host ranking itself, from the
stored pre-truncation cone galaxies (`dark_galaxies`, capped at 5000 purely
by sky probability -- kernel-independent), under each distance kernel:

  LCDM:  d_L(z) = dL_lcdm(z; H0=70)
  TEP:   d_L(z) = dL_lcdm(z; H0=68.18) / (1+z)

Each kernel ranks the SAME input galaxies with the SAME BAYESTAR per-pixel
posterior ansatz used in the original pipeline, keeps its own top-200, and
the weighted -2 ln L comparison then uses kernel-consistent pools.  No
LCDM-rank truncation enters the TEP evaluation at any stage.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_RAW = REPO / "data" / "raw"
SKYMAP_DIR = DATA_RAW / "skymaps"
MAP_PATH = DATA_RAW / "skymap_event_mapping.json"
OUT = REPO / "results" / "outputs" / "step_09r_kernel_consistent_rerank.json"

C_KM_S = 299792.458
OM = 0.315
H0_LCDM = 70.0
H0_TEP = 68.18
TOP_N = 200

SIGMA_V_PEC = 300.0
LENS_FRAC = 0.066
PEC_FLOOR = 0.002
FRAC_UNC = 0.15

# dense luminosity-distance grid (flat LCDM, Om=0.315); linear interp error < 1e-6
ZGRID = np.linspace(1e-4, 3.5, 20001)
_E = np.sqrt(OM * (1 + ZGRID) ** 3 + (1 - OM))
_DC = np.concatenate(([0.0], np.cumsum(0.5 * (1/_E[1:] + 1/_E[:-1]) * np.diff(ZGRID))))


def dl_grid(z, H0):
    dc = np.interp(z, ZGRID, _DC) * (C_KM_S / H0)
    return (1.0 + np.asarray(z, dtype=float)) * dc


def dl_lcdm70(z):
    return dl_grid(z, H0_LCDM)


def dl_tep(z):
    return dl_grid(z, H0_TEP) / (1.0 + np.asarray(z, dtype=float))


def asymmetric_fracs(dl, lo, hi):
    if dl is None or dl <= 0:
        return None, None
    if lo is not None and hi is not None:
        if lo < 0 or hi < dl:
            down = abs(lo) if lo < 0 else (dl - lo)
            up = abs(hi) if hi > dl else hi
            if down > 0 and up > 0:
                return down / dl, up / dl
            if down > 0:
                return down / dl, down / dl
            if up > 0:
                return up / dl, up / dl
        else:
            down = dl - lo
            up = hi - dl
            if down > 0 and up > 0:
                return down / dl, up / dl
    return None, None


def distance_sigma(dl_obs, dl_model, z, fd, fu):
    resid = dl_obs - dl_model
    if fd is not None and fu is not None:
        frac = fu if resid > 0 else fd
    else:
        frac = FRAC_UNC
    s_gw = frac * dl_obs
    z_eff = max(float(z), PEC_FLOOR)
    s_pec = SIGMA_V_PEC * dl_model / (C_KM_S * z_eff)
    s_lens = LENS_FRAC * float(z) * dl_model
    return float(np.sqrt(s_gw * s_gw + s_pec * s_pec + s_lens * s_lens))


def event_sigmas(evt, z, dl_model):
    dl_obs = evt["d_L_GR_Mpc"]
    fd, fu = asymmetric_fracs(dl_obs, evt.get("d_L_lower_Mpc"), evt.get("d_L_upper_Mpc"))
    return distance_sigma(dl_obs, dl_model, z, fd, fu)


def chi2_weighted(evt, dl_arr, logw):
    """Replica of step_09f._event_chi2_weighted."""
    dl_obs = evt["d_L_GR_Mpc"]
    fd, fu = asymmetric_fracs(dl_obs, evt.get("d_L_lower_Mpc"), evt.get("d_L_upper_Mpc"))
    if fd is None:
        fd = fu = evt.get("d_L_frac_uncertainty") or FRAC_UNC
    zp = evt["redshift_posterior"]  # only used for length in original; here arrays passed directly
    terms = []
    wsum = 0.0
    for j in range(len(dl_arr)):
        if not np.isfinite(logw[j]):
            continue
        z = float(dl_arr[j][1])  # (dl_model, z) tuples
        dlm = float(dl_arr[j][0])
        sigma = event_sigmas(evt, z, dlm)
        sm = distance_sigma(dl_obs, dlm, z, fd, fd)
        sp = distance_sigma(dl_obs, dlm, z, fu, fu)
        snorm = 0.5 * (sm + sp)
        ct = -0.5 * ((dl_obs - dlm) / sigma) ** 2 - np.log(snorm)
        wsum += float(np.exp(logw[j]))
        terms.append(logw[j] + ct)
    if not terms or wsum <= 0:
        return np.nan
    return -2.0 * float(np.logaddexp.reduce(terms) - np.log(wsum))


def read_skymap(path):
    from astropy.io import fits
    from astropy.table import Table
    with fits.open(path) as hdul:
        header = hdul[1].header
        nside = header.get("NSIDE")
        tab = Table.read(hdul[1])
    prob = np.asarray(tab["PROB"], dtype=float)
    distmu = np.asarray(tab["DISTMU"], dtype=float)
    distsigma = np.asarray(tab["DISTSIGMA"], dtype=float)
    distnorm = np.asarray(tab["DISTNORM"], dtype=float)
    valid = np.isfinite(distmu) & np.isfinite(distsigma) & (distsigma > 0)
    return dict(nside=nside, prob=prob, distmu=distmu, distsigma=distsigma,
                distnorm=distnorm, valid=valid)


def rank_kernel(galaxies, sky, dl_func):
    """Vectorized replica of dark_siren.rank_host_candidates use_distance=True,
    but WITHOUT the top-2000 LCDM-rank truncation: returns log posterior prob
    for every valid galaxy, normalized over the full valid list."""
    import healpy as hp
    nside = sky["nside"]
    prob = sky["prob"]
    distmu = sky["distmu"]
    distsigma = sky["distsigma"]
    distnorm = sky["distnorm"]
    valid = sky["valid"]

    zs = np.array([g.get("redshift") or np.nan for g in galaxies], dtype=float)
    ras = np.array([g.get("ra_deg", 0.0) for g in galaxies], dtype=float)
    decs = np.array([g.get("dec_deg", 0.0) for g in galaxies], dtype=float)
    ok = np.isfinite(zs) & (zs > 0)
    theta = np.radians(90.0 - decs)
    phi = np.radians(ras)
    pix = hp.ang2pix(nside, theta, phi)

    dl_gals = dl_func(zs)
    dl_sig = np.zeros(len(galaxies))
    zerr = np.array([g.get("redshift_err") or 0.0 for g in galaxies], dtype=float)
    mask_pz = ok & (zerr > 0.01)
    if mask_pz.any():
        zl = np.linspace(1e-4, max(3.5, float(np.nanmax(zs[ok])) * 1.2), 4096)
        dll = dl_func(zl)
        dddl = np.gradient(dll, zl)
        dl_sig[mask_pz] = np.abs(np.interp(zs[mask_pz], zl, dddl)) * zerr[mask_pz]

    valid_pix = valid[pix] & (prob[pix] > 0) & np.isfinite(distnorm[pix]) & (distnorm[pix] > 0)
    sel = ok & valid_pix
    logp = np.full(len(galaxies), -np.inf)
    mu = distmu[pix[sel]]
    sig = distsigma[pix[sel]]
    sig = np.sqrt(sig * sig + dl_sig[sel] * dl_sig[sel])
    x = (dl_gals[sel] - mu) / sig
    logp[sel] = (np.log(prob[pix[sel]]) + np.log(distnorm[pix[sel]])
                 + 2.0 * np.log(np.maximum(dl_gals[sel], 1e-10)) - 0.5 * x * x)

    fin = np.isfinite(logp)
    if not fin.any():
        return None
    log_norm = np.logaddexp.reduce(logp[fin])
    order = np.argsort(logp[fin])[::-1]
    idxs = np.where(fin)[0][order]
    return dict(idxs=idxs, logp=logp, dl=dl_gals, lognorm=log_norm, pix=pix)


def main():
    step02 = json.load(open(REPO / "results" / "outputs" / "step_02_independent_redshifts.json"))
    step04 = json.load(open(REPO / "results" / "outputs" / "step_04_compute_dl_tep.json"))
    mapping = json.load(open(MAP_PATH))

    ev04 = {}
    for e in step04.get("events", []):
        ev04[e.get("event_name")] = e
        if e.get("commonName"):
            ev04[e["commonName"]] = e

    events = [e for e in step02.get("events", [])
              if e.get("quality") == "independent" and e.get("dark_galaxies")
              and e.get("redshift_posterior")]
    print(f"independent events with dark_galaxies: {len(events)}")

    per_event = []
    n_missing_skymap = 0
    for e in events:
        name = e.get("commonName") or e.get("event_name")
        evn = e.get("event_name")
        gid = mapping.get(name) or mapping.get(evn)
        if gid is None and evn and "-v" in evn:
            gid = mapping.get(evn.split("-v")[0])
        if gid is None:
            n_missing_skymap += 1
            continue
        candidates = list(SKYMAP_DIR.glob(f"{gid}*_bayestar.fits*"))
        if not candidates:
            candidates = list(SKYMAP_DIR.glob(f"{gid}*.fits*"))
        if not candidates:
            n_missing_skymap += 1
            continue
        sky = read_skymap(candidates[0])
        gals = e["dark_galaxies"]

        rL = rank_kernel(gals, sky, dl_lcdm70)
        rT = rank_kernel(gals, sky, dl_tep)
        if rL is None or rT is None:
            n_missing_skymap += 1
            continue

        evt4 = ev04.get(name) or ev04.get(evn)
        if evt4 is None:
            continue

        out = {"event": name, "n_cone": len(gals)}
        for key, rk, dlfunc in (("lcdm", rL, dl_lcdm70), ("tep", rT, dl_tep)):
            top = rk["idxs"][:TOP_N]
            logw = rk["logp"][top] - rk["lognorm"]
            dlz = [(float(rk["dl"][i]), float(gals[i].get("redshift"))) for i in top]
            c = chi2_weighted(evt4, dlz, logw)
            zs_top = [gals[i].get("redshift") for i in top]
            out[key] = dict(chi2=float(c), zmax_pool=float(np.max(zs_top)),
                            zmed_pool=float(np.median(zs_top)))
        out["delta"] = out["tep"]["chi2"] - out["lcdm"]["chi2"]
        # coverage: does the full cone bracket the exact-match TEP redshift?
        zall = np.array([g.get("redshift") or np.nan for g in gals], dtype=float)
        zall = zall[np.isfinite(zall) & (zall > 0)]
        dl_gw = evt4["d_L_GR_Mpc"]
        zz = np.linspace(1e-3, 3.0, 6000)
        dt = dl_tep(zz)
        # find z* where dt crosses dl_gw (first crossing)
        ix = np.where(dt >= dl_gw)[0]
        zstar = float(zz[ix[0]]) if len(ix) else np.nan
        out["zstar_tep"] = zstar
        out["cone_zmax"] = float(np.max(zall))
        out["covered"] = bool(np.isfinite(zstar) and np.max(zall) >= zstar)
        per_event.append(out)
        print(f"  {name}: dchi2={out['delta']:+.2f} (lcdm {out['lcdm']['chi2']:.2f}, tep {out['tep']['chi2']:.2f}) cone_n={len(gals)}")

    totL = sum(p["lcdm"]["chi2"] for p in per_event)
    totT = sum(p["tep"]["chi2"] for p in per_event)
    cov = [p["delta"] for p in per_event if p.get("covered")]
    unc = [p["delta"] for p in per_event if not p.get("covered")]
    summary = dict(
        n_events=len(per_event),
        n_missing_skymap=n_missing_skymap,
        neg2lnL_lcdm_kernel_consistent=float(totL),
        neg2lnL_tep_kernel_consistent=float(totT),
        delta_tep_minus_lcdm=float(totT - totL),
        covered_n=len(cov), covered_sum_delta=float(sum(cov)),
        uncovered_n=len(unc), uncovered_sum_delta=float(sum(unc)),
        tep_preferred_n=sum(1 for p in per_event if p["delta"] < 0),
    )
    print(json.dumps(summary, indent=2))
    OUT.write_text(json.dumps(dict(summary=summary, per_event=per_event), indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
