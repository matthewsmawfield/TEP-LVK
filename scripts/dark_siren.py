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


_DESI_CACHE_MEMO = {}


def _load_desi_cache(cache_path):
    """Load the DESI npz cache once per process (healpix nside=64 indexed)."""
    key = str(cache_path)
    if key in _DESI_CACHE_MEMO:
        return _DESI_CACHE_MEMO[key]
    path = Path(cache_path)
    if not path.exists():
        _DESI_CACHE_MEMO[key] = None
        return None
    if path.suffix == ".npz":
        try:
            arr = np.load(path, allow_pickle=False)
            cat = {k: arr[k] for k in arr.files}
        except Exception:
            _DESI_CACHE_MEMO[key] = None
            return None
        if "_hpix" not in cat and "healpix" in cat:
            order = np.argsort(cat["healpix"], kind="stable")
            for k in list(cat):
                cat[k] = cat[k][order]
            uniq, starts, counts = np.unique(
                cat["healpix"], return_index=True, return_counts=True)
            cat["_hpix"], cat["_hpix_start"], cat["_hpix_count"] = uniq, starts, counts
    else:
        try:
            data = json.loads(path.read_text())
            rows = data.get("galaxies", [])
        except Exception:
            _DESI_CACHE_MEMO[key] = None
            return None
        if not rows:
            _DESI_CACHE_MEMO[key] = None
            return None
        cat = {
            "ra_deg": np.array([r["ra_deg"] for r in rows], dtype=float),
            "dec_deg": np.array([r["dec_deg"] for r in rows], dtype=float),
            "redshift": np.array([r["redshift"] for r in rows], dtype=float),
            "redshift_err": np.array([r.get("redshift_err", 0.0005) for r in rows], dtype=float),
            "targetid": np.array([r.get("targetid", i) for i, r in enumerate(rows)], dtype=np.int64),
            "rmag": np.array([r.get("rmag", 99.0) for r in rows], dtype=float),
        }
        import healpy as hp
        theta = np.radians(90.0 - cat["dec_deg"])
        phi = np.radians(cat["ra_deg"])
        cat["healpix"] = hp.ang2pix(64, theta, phi)
        order = np.argsort(cat["healpix"], kind="stable")
        for k in list(cat):
            cat[k] = cat[k][order]
        uniq, starts, counts = np.unique(
            cat["healpix"], return_index=True, return_counts=True)
        cat["_hpix"], cat["_hpix_start"], cat["_hpix_count"] = uniq, starts, counts
    _DESI_CACHE_MEMO[key] = cat
    return cat


def query_desi_cached_cone(cache_path, ra_deg, dec_deg, radius_deg, max_galaxies=200):
    """
    Query the DESI DR1 cache produced by step_01b_download_desi.py.

    Uses the nside=64 healpix index for a disc prefilter, then applies the
    exact angular-separation cut.  Supports the compact .npz columnar
    cache (preferred) or a legacy JSON 'galaxies' list.
    """
    import healpy as hp

    cat = _load_desi_cache(cache_path)
    if cat is None:
        return []

    nside = 64
    vec = hp.ang2vec(np.radians(90.0 - dec_deg), np.radians(ra_deg))
    # pixels fully + partially covered by the cone
    pixset = hp.query_disc(
        nside, vec, np.radians(radius_deg), inclusive=True, nest=False)
    hpix = cat["_hpix"]
    pos = np.searchsorted(hpix, pixset)
    row_idx = []
    for p, i0 in zip(pixset, pos):
        if i0 < len(hpix) and hpix[i0] == p:
            s, c = cat["_hpix_start"][i0], cat["_hpix_count"][i0]
            row_idx.append(np.arange(s, s + c))
    if not row_idx:
        return []
    rows = np.concatenate(row_idx)

    ra_all = cat["ra_deg"][rows]
    dec_all = cat["dec_deg"][rows]
    # great-circle separation
    cdec = np.cos(np.radians(dec_all))
    sdec = np.sin(np.radians(dec_all))
    cd0, sd0 = np.cos(np.radians(dec_deg)), np.sin(np.radians(dec_deg))
    dra = np.radians(ra_all - ra_deg)
    cos_sep = np.clip(sd0 * sdec + cd0 * cdec * np.cos(dra), -1, 1)
    sep = np.degrees(np.arccos(cos_sep))
    keep = sep <= radius_deg
    rows = rows[keep]
    sep = sep[keep]
    if len(rows) > max_galaxies:
        sel = np.argsort(sep)[:max_galaxies]
        rows = rows[sel]
        sep = sep[sel]

    z = cat["redshift"][rows]
    ze = cat["redshift_err"][rows]
    tid = cat["targetid"][rows]
    rmag = cat["rmag"][rows] if "rmag" in cat else np.full(len(rows), 99.0)
    hp64 = cat["healpix"][rows] if "healpix" in cat else np.full(len(rows), -1)
    ra_f = cat["ra_deg"][rows]
    dec_f = cat["dec_deg"][rows]

    return [
        {
            "name": f"DESI_{int(t)}",
            "catalog": "DESI_DR1",
            "ra_deg": float(a),
            "dec_deg": float(dd),
            "redshift": float(zz),
            "redshift_err": float(e),
            "redshift_source": "DESI_DR1_Z",
            "redshift_kind": "desi_spectroscopic",
            "bmag": 99.0,
            "rmag": float(r),
            "zmag": 99.0,
            "angular_sep_deg": float(s),
            "healpix64": int(h),
            "dist_mpc": None,
        }
        for t, a, dd, zz, e, r, s, h in zip(tid, ra_f, dec_f, z, ze, rmag, sep, hp64)
    ]


def query_desi_region(cache_path, region_pixset, max_galaxies=None,
                      skymap_dict=None, region_thr=None):
    """
    Return all DESI galaxies whose nside=64 healpix lies in `region_pixset`
    (an iterable of pixel indices).  This gives exact region coverage with
    no cone overshoot or nearest-to-centre cap bias.

    If `skymap_dict` + `region_thr` are given, rows outside the exact
    skymap region are dropped on the array side before dict
    materialisation (the nside=64 pixels tile the region coarsely, so the
    exact mask removes edge overshoot for free).
    """
    cat = _load_desi_cache(cache_path)
    if cat is None:
        return []
    hpix = cat["_hpix"]
    pixset = np.unique(np.asarray(list(region_pixset), dtype=np.int64))
    pos = np.searchsorted(hpix, pixset)
    row_idx = []
    for p, i0 in zip(pixset, pos):
        if i0 < len(hpix) and hpix[i0] == p:
            s, c = cat["_hpix_start"][i0], cat["_hpix_count"][i0]
            row_idx.append(np.arange(s, s + c))
    if not row_idx:
        return []
    rows = np.concatenate(row_idx)

    if skymap_dict is not None and region_thr is not None:
        keep = mask_in_region(
            cat["ra_deg"][rows], cat["dec_deg"][rows],
            skymap_dict, region_thr)
        rows = rows[keep]
    if max_galaxies is not None and len(rows) > max_galaxies:
        rows = rows[:max_galaxies]

    z = cat["redshift"][rows]
    ze = cat["redshift_err"][rows]
    tid = cat["targetid"][rows]
    rmag = cat["rmag"][rows] if "rmag" in cat else np.full(len(rows), 99.0)
    hp64 = cat["healpix"][rows]
    ra_f = cat["ra_deg"][rows]
    dec_f = cat["dec_deg"][rows]

    return [
        {
            "name": f"DESI_{int(t)}",
            "catalog": "DESI_DR1",
            "ra_deg": float(a),
            "dec_deg": float(dd),
            "redshift": float(zz),
            "redshift_err": float(e),
            "redshift_source": "DESI_DR1_Z",
            "redshift_kind": "desi_spectroscopic",
            "bmag": 99.0,
            "rmag": float(r),
            "zmag": 99.0,
            "angular_sep_deg": None,
            "healpix64": int(h),
            "dist_mpc": None,
        }
        for t, a, dd, zz, e, r, h in zip(tid, ra_f, dec_f, z, ze, rmag, hp64)
    ]


def region_pixels_nside64(skymap_dict, target_prob=0.95):
    """nside=64 pixel indices overlapping the skymap target-prob region."""
    import healpy as hp
    thr = region_prob_threshold(skymap_dict, target_prob=target_prob)
    nside = skymap_dict["nside"]
    region = np.where(skymap_dict["prob"] >= thr)[0]
    th, ph = hp.pix2ang(nside, region)
    return np.unique(hp.ang2pix(64, th, ph))


def cap_galaxies_by_sky(galaxies, skymap_dict, cap):
    """
    Keep the `cap` candidates with the largest sky-probability weight
    (model-independent) for storage.  Deep catalogs can return ~1e5-1e6
    candidates per region; the stored pool only needs to cover the
    candidates any downstream statistic could plausibly use.
    """
    import healpy as hp
    if not galaxies or len(galaxies) <= cap:
        return galaxies
    nside = skymap_dict["nside"]
    prob = skymap_dict["prob"]
    ra = np.array([g.get("ra_deg", 0.0) for g in galaxies])
    dec = np.array([g.get("dec_deg", 0.0) for g in galaxies])
    pix = hp.ang2pix(nside, np.radians(90.0 - dec), np.radians(ra))
    w = prob[pix]
    keep = np.argsort(w)[::-1][:cap]
    return [galaxies[int(i)] for i in keep]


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


def coverage_disc_centers(skymap_dict, target_prob=0.90, max_centers=24,
                          disc_radius_deg=20.0, stop_frac=0.95):
    """
    Greedy disc cover of the target-probability skymap region.

    LVK two-detector localizations are predominantly full great-circle
    rings spanning most of the sky; a single cone centred on the
    highest-probability pixel covers only a few percent of the probability
    mass.  This returns a list of (ra_deg, dec_deg, radius_deg) cones whose
    union encloses most of the target region, plus the covered probability
    fraction actually achieved.

    A fixed large disc radius (default 20 deg) is used: tiling a
    sky-spanning ring needs a disc diameter comparable to the ring width
    times the number of available centres, and empirically 20-deg cones
    reach ~95% region mass in ~10-24 cones on O3/O4-style maps.  Each
    iteration places the next centre on the highest-probability still-
    uncovered in-region pixel and stops early once `stop_frac` of the
    region mass is enclosed.  Galaxy-level overshoot is harmless because
    candidates are re-filtered to region membership downstream.
    """
    import healpy as hp

    prob = skymap_dict["prob"]
    nside = skymap_dict["nside"]

    sorted_prob = np.sort(prob)[::-1]
    cumsum = np.cumsum(sorted_prob)
    idx = np.searchsorted(cumsum, target_prob, side="right")
    if idx >= len(sorted_prob):
        idx = len(sorted_prob) - 1
    threshold = sorted_prob[idx]
    mask = np.where(prob >= threshold)[0]
    if len(mask) == 0:
        return [], 0.0

    # Unit vectors of in-region pixels
    theta, phi = hp.pix2ang(nside, mask)
    px = np.sin(theta) * np.cos(phi)
    py = np.sin(theta) * np.sin(phi)
    pz = np.cos(theta)
    vecs = np.vstack([px, py, pz]).T  # (N,3)

    uncovered = np.ones(len(mask), dtype=bool)
    prob_mask = prob[mask]
    total_prob = float(prob_mask.sum())
    covered_prob = 0.0
    centers = []

    cos_r = np.cos(np.radians(disc_radius_deg))
    while (uncovered.any() and len(centers) < max_centers
           and covered_prob / total_prob < stop_frac):
        # highest-probability uncovered pixel becomes the next centre
        idx_c = int(np.argmax(np.where(uncovered, prob_mask, -np.inf)))
        cv = vecs[idx_c]
        # angular distances to all uncovered pixels via dot product
        # (einsum avoids spurious Accelerate BLAS FP warnings from matmul)
        dots = np.einsum("ij,j->i", vecs, cv)
        inside = uncovered & (dots >= cos_r)
        centers.append((cv, disc_radius_deg))
        covered_prob += float(prob_mask[inside].sum())
        uncovered[inside] = False

    # Convert unit vectors back to ra/dec
    out = []
    for cv, r in centers:
        theta_c = np.arccos(np.clip(cv[2], -1.0, 1.0))
        phi_c = np.arctan2(cv[1], cv[0]) % (2.0 * np.pi)
        out.append((float(np.degrees(phi_c)),
                    float(90.0 - np.degrees(theta_c)),
                    float(r)))

    # Fraction of the target-region probability mass enclosed by the disc
    # union (conservative: disc overshoot outside the mask is not counted).
    region_covered = covered_prob / total_prob if total_prob > 0 else 0.0
    return out, float(min(region_covered, 1.0))


def region_prob_threshold(skymap_dict, target_prob=0.95):
    """
    Pixel-probability threshold enclosing `target_prob` of the skymap mass.
    Galaxies whose sky pixel meets this threshold lie inside the region.
    """
    prob = skymap_dict["prob"]
    sorted_prob = np.sort(prob)[::-1]
    cumsum = np.cumsum(sorted_prob)
    idx = np.searchsorted(cumsum, target_prob, side="right")
    if idx >= len(sorted_prob):
        idx = len(sorted_prob) - 1
    return float(sorted_prob[idx])


def pixel_in_region(ra_deg, dec_deg, skymap_dict, threshold):
    """True if (ra, dec) falls on a skymap pixel with prob >= threshold."""
    import healpy as hp

    theta = np.radians(90.0 - dec_deg)
    phi = np.radians(ra_deg)
    pix = hp.ang2pix(skymap_dict["nside"], theta, phi)
    return bool(skymap_dict["prob"][pix] >= threshold)


def mask_in_region(ras, decs, skymap_dict, threshold):
    """Vectorised pixel_in_region for large candidate pools."""
    import healpy as hp
    ras = np.asarray(ras, dtype=float)
    decs = np.asarray(decs, dtype=float)
    theta = np.radians(90.0 - decs)
    phi = np.radians(ras)
    pix = hp.ang2pix(skymap_dict["nside"], theta, phi)
    return skymap_dict["prob"][pix] >= threshold


def galaxy_sky_logprob(ra_deg, dec_deg, skymap_dict):
    """
    log P(galaxy | sky position only) — no distance term.

    Control channel: removes the ΛCDM distance prior entirely so a
    downstream fit can test how much of the ranked posterior is driven by
    the fiducial-cosmology distance gate versus pure sky position.
    """
    import healpy as hp

    nside = skymap_dict["nside"]
    prob = skymap_dict["prob"]
    theta = np.radians(90.0 - dec_deg)
    phi = np.radians(ra_deg)
    pix = hp.ang2pix(nside, theta, phi)
    if prob[pix] <= 0:
        return -np.inf
    return float(np.log(prob[pix]))


def galaxy_posterior_logprob(ra_deg, dec_deg, dl_gal_mpc, skymap_dict,
                             dl_gal_sigma=None):
    """
    Compute log P(galaxy | data) for a single galaxy.

    Returns the unnormalized log-posterior probability:
        log P(sky position) + log P(distance | sky position)

    dl_gal_sigma optionally convolves the galaxy-side distance
    uncertainty (from a photometric/estimated redshift) into the pixel
    distance kernel; spectroscopic candidates should pass None.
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

    dn = skymap_dict["distnorm"][pix]
    if not np.isfinite(dn) or dn <= 0:
        return -np.inf

    log_p_sky = np.log(prob[pix])
    mu = distmu[pix]
    sigma = distsigma[pix]
    if dl_gal_sigma and dl_gal_sigma > 0:
        sigma = float(np.sqrt(sigma * sigma + dl_gal_sigma * dl_gal_sigma))

    # BAYESTAR distance posterior ansatz per pixel:
    #   p(d|pix,data) ∝ DISTNORM * d^2 * exp(-(d-mu)^2/2 sigma^2)
    # The d^2 factor is the uniform-volume PE prior, already folded into
    # the returned Gaussian ansatz; omitting it would leave the prior
    # divided out and bias the association.
    x = (dl_gal_mpc - mu) / sigma
    log_p_dist = (np.log(dn)
                  + 2.0 * np.log(max(dl_gal_mpc, 1e-10))
                  - 0.5 * x * x)

    return float(log_p_sky + log_p_dist)


def galaxy_posterior_prob(ra_deg, dec_deg, dl_gal_mpc, skymap_dict):
    """
    Compute P(galaxy | data) for a single galaxy (legacy wrapper).
    """
    log_p = galaxy_posterior_logprob(ra_deg, dec_deg, dl_gal_mpc, skymap_dict)
    return float(np.exp(log_p)) if np.isfinite(log_p) else 0.0


def dl_lut(zs, dl_lcdm_func, n_points=2049, pad_lo=0.5, pad_hi=1.2,
           return_grid=False):
    """
    Fast d_L lookup table for a list/array of redshifts.

    `luminosity_distance_lcdm` costs ~10 ms per scalar call (numerical
    quadrature); a smooth log-spaced LUT + linear interpolation is
    accurate to ~1e-4 and vectorises candidate-pool gates.
    """
    zs = np.asarray(zs, dtype=float)
    ok = np.isfinite(zs) & (zs > 0)
    out = np.full(zs.shape, np.nan)
    if not ok.any():
        return (out, (np.array([]), np.array([]))) if return_grid else out
    zlo, zhi = float(np.nanmin(zs[ok])), float(np.nanmax(zs[ok]))
    lut_z = np.linspace(max(zlo * pad_lo, 1e-4), zhi * pad_hi, n_points)
    try:
        lut_dl = np.asarray(dl_lcdm_func(lut_z), dtype=float)
    except Exception:
        lut_dl = np.array([dl_lcdm_func(z) for z in lut_z], dtype=float)
    out[ok] = np.interp(zs[ok], lut_z, lut_dl)
    if return_grid:
        return out, (lut_z, lut_dl)
    return out


def rank_host_candidates(galaxies, skymap_dict, dl_lcdm_func,
                         use_distance=True):
    """
    Rank host-galaxy candidates with the 3D GW skymap posterior.

    With use_distance=True (default) candidates are scored by
    log P(sky) + log P(distance | sky), where the galaxy's spectroscopic
    redshift is converted to distance through `dl_lcdm_func` — this is the
    standard dark-siren association but injects the fiducial ΛCDM map into
    the weights. With use_distance=False the score is sky-probability only:
    kept as a bias control posterior.

    Returns candidates sorted by decreasing posterior, with posterior fields
    added to every valid candidate. This is used downstream for transparent
    host marginalization rather than storing only one best host.
    """
    if not galaxies or skymap_dict is None:
        return []

    import healpy as hp
    nside = skymap_dict["nside"]
    prob = skymap_dict["prob"]
    distmu = skymap_dict["distmu"]
    distsigma = skymap_dict["distsigma"]
    distnorm = skymap_dict["distnorm"]
    valid = skymap_dict["valid"]

    zs = np.array([g.get("redshift") or np.nan for g in galaxies], dtype=float)
    ras = np.array([g.get("ra_deg", 0.0) for g in galaxies], dtype=float)
    decs = np.array([g.get("dec_deg", 0.0) for g in galaxies], dtype=float)
    ok = np.isfinite(zs) & (zs > 0)
    if not ok.any():
        return []

    theta = np.radians(90.0 - decs)
    phi = np.radians(ras)
    pix = hp.ang2pix(nside, theta, phi)

    log_probs = np.full(len(galaxies), -np.inf)
    dl_gals = np.full(len(galaxies), np.nan)

    if use_distance:
        # z -> d_L lookup table (smooth; avoids per-galaxy quad calls)
        dl_gals, (lut_z, lut_dl) = dl_lut(
            zs, dl_lcdm_func, return_grid=True)
        # per-galaxy distance sigma from redshift_err (photo-z only)
        dl_sig = np.zeros(len(galaxies))
        zerr = np.array([g.get("redshift_err") or 0.0 for g in galaxies],
                        dtype=float)
        mask_pz = ok & (zerr > 0.01)
        if mask_pz.any():
            dddl = np.gradient(lut_dl, lut_z)
            dl_sig[mask_pz] = np.abs(
                np.interp(zs[mask_pz], lut_z, dddl)) * zerr[mask_pz]

        valid_pix = valid[pix] & (prob[pix] > 0) & np.isfinite(
            distnorm[pix]) & (distnorm[pix] > 0)
        sel = ok & valid_pix
        mu = distmu[pix[sel]]
        sig = distsigma[pix[sel]]
        sig = np.sqrt(sig * sig + dl_sig[sel] * dl_sig[sel])
        x = (dl_gals[sel] - mu) / sig
        log_probs[sel] = (np.log(prob[pix[sel]])
                          + np.log(distnorm[pix[sel]])
                          + 2.0 * np.log(np.maximum(dl_gals[sel], 1e-10))
                          - 0.5 * x * x)
    else:
        sel = ok & (prob[pix] > 0)
        log_probs[sel] = np.log(prob[pix[sel]])

    idx_ok = np.where(np.isfinite(log_probs))[0]
    if len(idx_ok) == 0:
        return []

    lp = log_probs[idx_ok]
    order = np.argsort(lp)[::-1]
    sorted_idx = idx_ok[order]
    log_norm = np.logaddexp.reduce(lp)

    # Callers consume at most the top few hundred candidates; with
    # million-galaxy DESI pools, materializing dicts for the whole tail
    # is wasted work.  Normalization already used the full logsumexp.
    MAX_RANKED = 2000
    sorted_idx = sorted_idx[:MAX_RANKED]

    ranked = []
    for rank, idx in enumerate(sorted_idx, start=1):
        gal = dict(galaxies[idx])
        gal["dl_lcdm"] = float(dl_gals[idx]) if np.isfinite(dl_gals[idx]) else None
        gw_dist = distmu[pix[idx]]
        gw_sigma = distsigma[pix[idx]]

        gal["posterior_logprob"] = float(log_probs[idx])
        gal["posterior_weight"] = float(np.exp(log_probs[idx] - log_norm))
        gal["posterior_prob"] = float(np.exp(log_probs[idx]))
        gal["posterior_rank"] = rank

        if gw_dist > 0 and gal["dl_lcdm"] is not None and gal["dl_lcdm"] > 0:
            gal["dl_consistency_ratio"] = float(gal["dl_lcdm"] / gw_dist)
            gal["dl_consistency_sigma"] = float(
                abs(gal["dl_lcdm"] - gw_dist) / gw_sigma
            )
        else:
            gal["dl_consistency_ratio"] = None
            gal["dl_consistency_sigma"] = None

        ranked.append(gal)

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
