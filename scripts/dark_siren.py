#!/usr/bin/env python3
"""
TEP-LVK Dark Siren Analysis Module

Bayesian host-galaxy association for GW dark sirens using
3D HEALPix skymaps from GraceDB.

Requires: astropy, numpy, healpy
"""

import time
from pathlib import Path
import csv
import json
from urllib.request import urlopen, Request
from urllib.error import HTTPError

import numpy as np

# GraceDB public API endpoints
GRACEDB_API = "https://gracedb.ligo.org/api"


def angular_separation_deg(ra1, dec1, ra2, dec2):
    """Angular separation in degrees."""
    dra = np.radians(float(ra2) - float(ra1))
    ddec = np.radians(float(dec2) - float(dec1))
    a = (
        np.sin(ddec / 2.0) ** 2
        + np.cos(np.radians(float(dec1)))
        * np.cos(np.radians(float(dec2)))
        * np.sin(dra / 2.0) ** 2
    )
    return float(np.degrees(2.0 * np.arcsin(np.sqrt(min(1.0, a)))))


def query_local_desi_cone(
    catalog_path,
    ra_deg,
    dec_deg,
    radius_deg,
    max_galaxies=200,
):
    """
    Query a local DESI DR1-style CSV/TSV/JSON subset for redshift-bearing galaxies.

    This intentionally expects a local subset, not the full multi-million-row DR1
    product. Supported column aliases include RA/TARGET_RA, DEC/TARGET_DEC,
    Z/redshift, ZERR/redshift_err, TARGETID/name, and MAG_R/rmag.
    """
    if not catalog_path:
        return []
    path = Path(catalog_path)
    if not path.exists():
        return []

    rows = _read_local_catalog_rows(path)
    galaxies = []
    for row in rows:
        ra_g = _first_float(row, ("RA", "ra", "TARGET_RA", "target_ra"))
        dec_g = _first_float(row, ("DEC", "dec", "TARGET_DEC", "target_dec"))
        z = _first_float(row, ("Z", "z", "redshift", "REDSHIFT"))
        if ra_g is None or dec_g is None or z is None or z <= 0.0:
            continue
        sep = angular_separation_deg(ra_deg, dec_deg, ra_g, dec_g)
        if sep > radius_deg:
            continue

        zerr = _first_float(row, ("ZERR", "zerr", "redshift_err"), default=0.0005)
        name = _first_value(row, ("TARGETID", "targetid", "name", "object_id"), "")
        rmag = _first_float(row, ("MAG_R", "rmag", "RMAG", "mag_r"))
        bmag = _first_float(row, ("Bmag", "BMAG", "bmag"))
        if bmag is None and rmag is not None:
            bmag = rmag

        galaxies.append({
            "name": str(name) if name else f"DESI_DR1_{len(galaxies) + 1}",
            "catalog": "DESI_DR1_local",
            "ra_deg": ra_g,
            "dec_deg": dec_g,
            "redshift": z,
            "redshift_err": zerr,
            "redshift_source": "DESI_DR1_Z",
            "redshift_kind": "desi_spectroscopic",
            "bmag": bmag if bmag is not None else 99.0,
            "angular_sep_deg": sep,
            "dist_mpc": None,
        })

    galaxies.sort(key=lambda gal: gal["angular_sep_deg"])
    return galaxies[:max_galaxies]


def query_desi_cached_cone(cache_path, ra_deg, dec_deg, radius_deg, max_galaxies=200):
    """
    Query the DESI DR1 JSON cache produced by step_01b_download_desi.py.

    The cache is a JSON file with a 'galaxies' list, each item having:
    ra_deg, dec_deg, redshift, redshift_err, targetid, gmag, rmag, zmag.
    """
    if not cache_path:
        return []
    path = Path(cache_path)
    if not path.exists():
        return []

    try:
        data = json.loads(path.read_text())
        rows = data.get("galaxies", [])
    except Exception:
        return []

    galaxies = []
    for row in rows:
        ra_g = row.get("ra_deg")
        dec_g = row.get("dec_deg")
        z = row.get("redshift")
        if ra_g is None or dec_g is None or z is None or z <= 0.0:
            continue
        sep = angular_separation_deg(ra_deg, dec_deg, ra_g, dec_g)
        if sep > radius_deg:
            continue

        galaxies.append({
            "name": f"DESI_{row.get('targetid', len(galaxies) + 1)}",
            "catalog": "DESI_DR1",
            "ra_deg": float(ra_g),
            "dec_deg": float(dec_g),
            "redshift": float(z),
            "redshift_err": row.get("redshift_err", 0.0005),
            "redshift_source": "DESI_DR1_Z",
            "redshift_kind": "desi_spectroscopic",
            "bmag": row.get("gmag", 99.0),
            "rmag": row.get("rmag", 99.0),
            "zmag": row.get("zmag", 99.0),
            "angular_sep_deg": sep,
            "dist_mpc": None,
        })

    galaxies.sort(key=lambda gal: gal["angular_sep_deg"])
    return galaxies[:max_galaxies]


def _read_local_catalog_rows(path):
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data = data.get("rows") or data.get("data") or data.get("galaxies") or []
        return data if isinstance(data, list) else []

    delimiter = "\t" if path.suffix == ".tsv" else ","
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def _first_value(row, keys, default=None):
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _first_float(row, keys, default=None):
    value = _first_value(row, keys, default=None)
    if value is None:
        return default
    try:
        out = float(value)
    except Exception:
        return default
    return out if np.isfinite(out) else default

def query_gracedb_id(common_name, catalog_source="GWTC-4.1", timeout=20):
    """Query GWOSC per-event API for the GraceDB superevent ID."""
    url = f"https://gwosc.org/eventapi/json/{catalog_source}/{common_name}/"
    try:
        req = Request(url, headers={"User-Agent": "TEP-LVK-pipeline/0.1"})
        with urlopen(req, timeout=timeout) as response:
            import json
            data = json.loads(response.read().decode())
            events = data.get("events", {})
            for _, ed in events.items():
                gid = ed.get("gracedb_id")
                if gid:
                    return gid
    except Exception:
        pass
    return None


def download_skymap(gracedb_id, skymap_dir, filename="bayestar.fits.gz",
                    timeout=120, max_retries=2):
    """
    Download a 3D skymap from GraceDB public API.

    Returns the local file path, or None on failure.
    """
    skymap_dir = Path(skymap_dir)
    skymap_dir.mkdir(parents=True, exist_ok=True)
    outpath = skymap_dir / f"{gracedb_id}_{filename}"

    if outpath.exists():
        return str(outpath)

    url = f"{GRACEDB_API}/superevents/{gracedb_id}/files/{filename}"
    for attempt in range(max_retries):
        try:
            req = Request(url, headers={"User-Agent": "TEP-LVK-pipeline/0.1"})
            with urlopen(req, timeout=timeout) as response:
                with open(outpath, "wb") as f:
                    f.write(response.read())
            return str(outpath)
        except HTTPError as e:
            if e.code == 404 and filename == "bayestar.fits.gz":
                # Fallback to multiorder.fits if available
                filename = "bayestar.multiorder.fits"
                url = f"{GRACEDB_API}/superevents/{gracedb_id}/files/{filename}"
                continue
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
    return None


def read_skymap(path):
    """
    Read a HEALPix skymap FITS file.

    Returns a dict with:
        nside, prob (np.array), distmu (np.array),
        distsigma (np.array), distnorm (np.array)
    """
    try:
        from astropy.io import fits
        from astropy.table import Table
    except ImportError:
        raise ImportError("astropy is required for skymap reading")

    with fits.open(path) as hdul:
        header = hdul[1].header
        nside = header.get("NSIDE")
        skymap = Table.read(hdul[1])

    prob = np.asarray(skymap["PROB"], dtype=float)
    distmu = np.asarray(skymap["DISTMU"], dtype=float)
    distsigma = np.asarray(skymap["DISTSIGMA"], dtype=float)
    distnorm = np.asarray(skymap["DISTNORM"], dtype=float)

    # Mask invalid distance values (some pixels have no distance info)
    valid = np.isfinite(distmu) & np.isfinite(distsigma) & (distsigma > 0)

    return {
        "nside": nside,
        "prob": prob,
        "distmu": distmu,
        "distsigma": distsigma,
        "distnorm": distnorm,
        "valid": valid,
    }


def compute_90cr_radius(skymap_dict):
    """
    Approximate angular radius (degrees) of the 90%% credible region.

    Computes the equivalent circular radius from the 90%%-CR area.
    This avoids the wrap-around artefacts that plague variance-based
    estimates for ring-shaped localizations.

    For well-localized events this is small; for single-detector events
    it can be ~90 deg (hemisphere-scale).  Returns None for empty maps.
    """
    import healpy as hp

    prob = skymap_dict["prob"]
    nside = skymap_dict["nside"]

    sorted_prob = np.sort(prob)[::-1]
    cumsum = np.cumsum(sorted_prob)
    idx_90 = np.searchsorted(cumsum, 0.9, side="right")
    if idx_90 >= len(sorted_prob):
        return None

    threshold = sorted_prob[idx_90]
    in_90 = prob >= threshold
    pix_in_90 = np.where(in_90)[0]

    if len(pix_in_90) == 0:
        return None

    # Equivalent circular radius from pixel area
    npix_total = hp.nside2npix(nside)
    area_per_pix = 4.0 * np.pi / npix_total  # steradians
    area_total = len(pix_in_90) * area_per_pix
    area_sq_deg = area_total * (180.0 / np.pi) ** 2
    radius = np.sqrt(area_sq_deg / np.pi)
    return float(radius)


def galaxy_posterior_logprob(ra_deg, dec_deg, dl_gal_mpc, skymap_dict):
    """
    Compute log P(galaxy | data) for a single galaxy.

    Returns the unnormalized log-posterior probability:
        log P(sky position) + log P(distance | sky position)
    """
    import healpy as hp
    from scipy.stats import norm

    nside = skymap_dict["nside"]
    prob = skymap_dict["prob"]
    distmu = skymap_dict["distmu"]
    distsigma = skymap_dict["distsigma"]
    valid = skymap_dict["valid"]

    theta = np.radians(90.0 - dec_deg)
    phi = np.radians(ra_deg)
    pix = hp.ang2pix(nside, theta, phi)

    if not valid[pix] or prob[pix] <= 0:
        return -np.inf

    log_p_sky = np.log(prob[pix])
    mu = distmu[pix]
    sigma = distsigma[pix]

    # Gaussian distance log-likelihood
    log_p_dist = norm.logpdf(dl_gal_mpc, loc=mu, scale=sigma)

    return float(log_p_sky + log_p_dist)


def galaxy_posterior_prob(ra_deg, dec_deg, dl_gal_mpc, skymap_dict):
    """
    Compute P(galaxy | data) for a single galaxy (legacy wrapper).
    """
    log_p = galaxy_posterior_logprob(ra_deg, dec_deg, dl_gal_mpc, skymap_dict)
    return float(np.exp(log_p)) if np.isfinite(log_p) else 0.0


def rank_host_candidates(galaxies, skymap_dict, dl_lcdm_func):
    """
    Rank host-galaxy candidates with the 3D GW skymap posterior.

    Returns candidates sorted by decreasing posterior, with posterior fields
    added to every valid candidate. This is used downstream for transparent
    host marginalization rather than storing only one best host.
    """
    if not galaxies or skymap_dict is None:
        return []

    log_probs = []
    valid_gals = []

    for gal in galaxies:
        z = gal.get("redshift")
        if z is None or z <= 0:
            continue
        try:
            dl_gal = dl_lcdm_func(z)
        except Exception:
            continue

        log_p = galaxy_posterior_logprob(
            gal.get("ra_deg", 0.0),
            gal.get("dec_deg", 0.0),
            dl_gal,
            skymap_dict,
        )
        if np.isfinite(log_p):
            valid_gals.append({**gal, "dl_lcdm": dl_gal})
            log_probs.append(log_p)

    if not valid_gals:
        return []

    log_probs = np.asarray(log_probs, dtype=float)
    sorted_idx = np.argsort(log_probs)[::-1]
    log_norm = np.logaddexp.reduce(log_probs)

    import healpy as hp
    nside = skymap_dict["nside"]

    ranked = []
    for rank, idx in enumerate(sorted_idx, start=1):
        gal = valid_gals[idx]
        theta = np.radians(90.0 - gal["dec_deg"])
        phi = np.radians(gal["ra_deg"])
        pix = hp.ang2pix(nside, theta, phi)
        gw_dist = skymap_dict["distmu"][pix]
        gw_sigma = skymap_dict["distsigma"][pix]

        augmented = dict(gal)
        augmented["posterior_logprob"] = float(log_probs[idx])
        augmented["posterior_weight"] = float(np.exp(log_probs[idx] - log_norm))
        augmented["posterior_prob"] = float(np.exp(log_probs[idx]))
        augmented["posterior_rank"] = rank

        if gw_dist > 0 and gal["dl_lcdm"] > 0:
            augmented["dl_consistency_ratio"] = float(gal["dl_lcdm"] / gw_dist)
            augmented["dl_consistency_sigma"] = float(
                abs(gal["dl_lcdm"] - gw_dist) / gw_sigma
            )
        else:
            augmented["dl_consistency_ratio"] = None
            augmented["dl_consistency_sigma"] = None

        ranked.append(augmented)

    if len(ranked) > 1:
        ranked[0]["posterior_ratio"] = float(
            np.exp(ranked[0]["posterior_logprob"] - ranked[1]["posterior_logprob"])
        )
    else:
        # Single galaxy: cap at 999.0 to keep JSON finite while indicating
        # near-certain host association.
        ranked[0]["posterior_ratio"] = 999.0

    for gal in ranked[1:]:
        gal["posterior_ratio"] = None

    return ranked


def select_best_host(galaxies, skymap_dict, dl_lcdm_func):
    """
    Select the best host galaxy from a list using Bayesian skymap association.

    Parameters
    ----------
    galaxies : list of dict
        Each dict must have keys: "ra", "dec", "redshift", "redshift_err", "name"
    skymap_dict : dict
        Output of read_skymap().
    dl_lcdm_func : callable
        Function dl_lcdm_func(z) returning luminosity distance in Mpc.
    Returns
    -------
    dict or None
        The best galaxy dict augmented with keys:
            "posterior_prob", "posterior_rank", "posterior_ratio",
            "dl_consistency_ratio"
        Returns None if no valid galaxy is found.
    """
    ranked = rank_host_candidates(galaxies, skymap_dict, dl_lcdm_func)
    return ranked[0] if ranked else None
