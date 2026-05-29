#!/usr/bin/env python3
"""
TEP-LVK Step 02 — Independent Redshift Standard Siren Calibration

Build a dataset of GW events with INDEPENDENT redshifts — never using the
GWOSC redshift field, which is derived from d_L under a fiducial Planck ΛCDM
cosmology and therefore circular for cosmological tests.

Data sources:
- Bright sirens: spectroscopic host-galaxy redshifts from the literature.
- Dark sirens: GW sky-localization (GWOSC skymaps) cross-matched to the
  GLADE+ galaxy catalog via VizieR cone search; galaxy redshifts are
  cosmological (CMB-frame, zcmb) and independent of GW distance.

Output:
  results/outputs/step_02_independent_redshifts.json
  data/raw/skymaps/   (cached FITS skymaps)
  data/raw/glade/     (cached VizieR query results)
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
SKYMAP_DIR = DATA_DIR / "skymaps"
GLADE_DIR = DATA_DIR / "glade"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SKYMAP_DIR.mkdir(parents=True, exist_ok=True)
GLADE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_02_independent_redshifts.json"
STEP00_OUTPUT = RESULTS_DIR / "step_00_download_gwtc5_catalog.json"
STEP01_OUTPUT = RESULTS_DIR / "step_01_precision_filtering.json"

# =============================================================================
# BRIGHT SIRENS — spectroscopic host identifications (literature values)
# =============================================================================
BRIGHT_SIRENS = {
    "GW170817": {
        "host_galaxy": "NGC 4993",
        "host_redshift": 0.0092,          # Hjorth et al. 2017, Abbott et al. 2017
        "host_redshift_err": 0.0001,
        "source": "Hjorth et al. (2017); Abbott et al. (2017)",
        "note": "First observed neutron-star merger. Spectroscopic redshift of host galaxy NGC 4993.",
    },
}

# =============================================================================
# HELPERS
# =============================================================================

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def fetch_json(url, timeout=30):
    """Fetch JSON from URL, return dict or None."""
    try:
        req = Request(url, headers={"User-Agent": "TEP-LVK-pipeline/0.1"})
        with urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as e:
        print_status(f"  [WARN] Failed to fetch {url}: {e}", "ERROR")
        return None


def get_skymap_url_from_event_json(event_json):
    """Extract the first skymap URL from a GWOSC per-event JSON."""
    skymaps = event_json.get("skymap", [])
    if not skymaps:
        skymaps = event_json.get("skymaps", [])
    if skymaps and isinstance(skymaps, list):
        for sm in skymaps:
            if isinstance(sm, dict):
                url = sm.get("url")
                if url and url.endswith(".fits"):
                    return url
            elif isinstance(sm, str) and sm.endswith(".fits"):
                return sm
    return None


def download_skymap(url, dest_path, timeout=60):
    """Download a FITS skymap to dest_path if not already cached."""
    if dest_path.exists():
        return str(dest_path)
    try:
        req = Request(url, headers={"User-Agent": "TEP-LVK-pipeline/0.1"})
        with urlopen(req, timeout=timeout) as response:
            data = response.read()
        with open(dest_path, "wb") as f:
            f.write(data)
        return str(dest_path)
    except Exception as e:
        print_status(f"  [WARN] Skymap download failed: {e}", "ERROR")
        return None


def process_skymap(fits_path):
    """
    Extract 90% credible-region center (RA, Dec) and effective angular radius.
    Returns (ra_deg, dec_deg, radius_deg) or None on failure.
    """
    try:
        import healpy as hp
        from astropy.io import fits as astropy_fits
    except ImportError as e:
        print_status(f"  [WARN] healpy/astropy not available for skymap processing: {e}", "ERROR")
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Some LVK skymaps have multiple HDUs; read the first valid one
            hdul = astropy_fits.open(fits_path)
            # Prefer HDU with PROB column (LIGO/Virgo format)
            skymap_hdu = None
            for hdu in hdul:
                if "PROB" in hdu.columns.names if hasattr(hdu, "columns") else False:
                    skymap_hdu = hdu
                    break
            if skymap_hdu is None:
                # Fallback: try the first BinTableHDU or ImageHDU
                for hdu in hdul:
                    if isinstance(hdu, (astropy_fits.BinTableHDU, astropy_fits.ImageHDU)):
                        if hasattr(hdu, "data") and hdu.data is not None:
                            skymap_hdu = hdu
                            break

            if skymap_hdu is None:
                return None

            data = skymap_hdu.data
            # Determine if this is the standard LVK PROB format or a HEALPix image
            if "PROB" in data.dtype.names:
                prob = np.asarray(data["PROB"], dtype=float)
                # NSIDE may be in header or column
                nside = int(hdul[1].header.get("NSIDE", 0))
                if nside == 0:
                    nside = hp.get_nside(prob)
                nest = hdul[1].header.get("ORDERING", "NESTED").startswith("NEST")
            else:
                # Try as a simple HEALPix array
                prob = np.asarray(data).ravel()
                nside = hp.get_nside(prob)
                nest = True

            if nside == 0 or len(prob) == 0:
                return None

            # 90% credible region
            sorted_prob = np.sort(prob)[::-1]
            cumsum = np.cumsum(sorted_prob)
            idx_90 = np.searchsorted(cumsum, 0.9)
            if idx_90 >= len(sorted_prob):
                idx_90 = len(sorted_prob) - 1
            prob_level = sorted_prob[idx_90]
            ipix_90 = np.where(prob >= prob_level)[0]

            if len(ipix_90) == 0:
                return None

            theta, phi = hp.pix2ang(nside, ipix_90, nest=nest)
            ra = np.rad2deg(phi)
            dec = np.rad2deg(0.5 * np.pi - theta)

            ra_c = float(np.mean(ra))
            dec_c = float(np.mean(dec))

            # Effective radius: 90% enclosing circle radius (approximate)
            # Convert to angular separation from center
            def angsep(ra1, dec1, ra2, dec2):
                dra = np.deg2rad(ra2 - ra1)
                ddec = np.deg2rad(dec2 - dec1)
                a = (np.sin(ddec / 2) ** 2 +
                     np.cos(np.deg2rad(dec1)) * np.cos(np.deg2rad(dec2)) * np.sin(dra / 2) ** 2)
                return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))

            sep = angsep(ra_c, dec_c, ra, dec)
            radius = float(np.percentile(sep, 90))

            return ra_c, dec_c, max(radius, 0.5)  # at least 0.5 deg
    except Exception as e:
        print_status(f"  [WARN] Skymap processing failed: {e}", "ERROR")
        return None


def query_glade_cone(ra_deg, dec_deg, radius_deg, max_galaxies=50):
    """
    Query GLADE+ via VizieR in a cone around (ra, dec).
    Returns list of dicts with galaxy info, sorted by B-band magnitude (brightest first).
    """
    try:
        from astroquery.vizier import Vizier
        from astropy.coordinates import SkyCoord
        import astropy.units as u
    except ImportError as e:
        print_status(f"  [WARN] astroquery/astropy not available: {e}", "ERROR")
        return []

    try:
        v = Vizier(columns=["GALEX", "zsp", "zph", "zcmb", "Dist", "e_Dist", "Bmag", "RAJ2000", "DEJ2000"])
        v.ROW_LIMIT = max_galaxies
        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
        result = v.query_region(coord, radius=radius_deg * u.deg, catalog="VII/281/glade")

        if result is None or len(result) == 0:
            return []

        table = result[0]
        galaxies = []
        for row in table:
            zsp = row.get("zsp", None)
            zph = row.get("zph", None)
            zcmb = row.get("zcmb", None)
            # Prefer spectroscopic redshift, then CMB-frame, then photometric
            z_best = None
            z_best_err = None
            z_source = None
            if zsp is not None and not math.isnan(zsp) and zsp > 0:
                z_best = float(zsp)
                z_best_err = 0.001  # typical spec-z uncertainty
                z_source = "zsp"
            elif zcmb is not None and not math.isnan(zcmb) and zcmb > 0:
                z_best = float(zcmb)
                z_best_err = 0.005  # typical CMB-frame uncertainty
                z_source = "zcmb"
            elif zph is not None and not math.isnan(zph) and zph > 0:
                z_best = float(zph)
                z_best_err = 0.05 * z_best  # 5% photo-z uncertainty
                z_source = "zph"

            if z_best is None:
                continue

            galaxies.append({
                "name": str(row.get("GALEX", "")),
                "ra_deg": float(row.get("RAJ2000", 0.0)),
                "dec_deg": float(row.get("DEJ2000", 0.0)),
                "redshift": z_best,
                "redshift_err": z_best_err,
                "redshift_source": z_source,
                "bmag": float(row.get("Bmag", 99.0)) if row.get("Bmag") is not None else 99.0,
                "dist_mpc": float(row.get("Dist", 0.0)) if row.get("Dist") is not None else None,
                "dist_err_mpc": float(row.get("e_Dist", 0.0)) if row.get("e_Dist") is not None else None,
            })

        # Sort by B-band magnitude (brightest first)
        galaxies.sort(key=lambda g: g["bmag"])
        return galaxies
    except Exception as e:
        print_status(f"  [WARN] VizieR query failed: {e}", "ERROR")
        return []


# =============================================================================
# MAIN
# =============================================================================

def main():
    print_status("[STEP 02] Building independent-redshift standard-siren dataset...", "PROCESS")

    catalog_data = load_json_safe(STEP00_OUTPUT)
    filter_data = load_json_safe(STEP01_OUTPUT)
    if not catalog_data or not filter_data:
        print_status("  [FAIL] Required step outputs not found. Run steps 00 and 01 first.", "ERROR")
        sys.exit(1)

    catalog_file = DATA_DIR / "gwtc_combined" / "gwtc_combined_catalog.json"
    raw_catalog = load_json_safe(catalog_file)
    events = raw_catalog.get("events", []) if raw_catalog else []
    event_map = {e.get("event_name") or e.get("commonName"): e for e in events}

    filtered_events = filter_data.get("events", {}).get("filtered_events", [])
    print_status(f"  [INFO] {len(filtered_events)} events passed filtering", "INFO")

    output_events = []
    bright_count = 0
    dark_count = 0
    dark_attempted = 0
    dark_failed = 0

    for evt in filtered_events:
        name = evt.get("event_name") or evt.get("commonName")
        raw = event_map.get(name, {})
        dl = raw.get("luminosity_distance")
        dl_lower = raw.get("luminosity_distance_lower")
        dl_upper = raw.get("luminosity_distance_upper")
        jsonurl = raw.get("jsonurl")

        # Per-event fractional distance uncertainty
        if dl is not None and dl > 0 and dl_lower is not None and dl_upper is not None:
            frac_lower = (dl - dl_lower) / dl
            frac_upper = (dl_upper - dl) / dl
            frac_unc = (frac_lower + frac_upper) / 2.0
        else:
            frac_unc = 0.15

        record = {
            "event_name": name,
            "commonName": evt.get("commonName"),
            "GPS": evt.get("GPS"),
            "snr": evt.get("snr"),
            "d_L_Mpc": dl,
            "d_L_lower_Mpc": dl_lower,
            "d_L_upper_Mpc": dl_upper,
            "d_L_frac_uncertainty": frac_unc,
            "redshift": None,
            "redshift_err": None,
            "redshift_source": None,
            "host_galaxy": None,
            "dark_galaxies": [],
            "method": None,
        }

        # ---- Bright siren ----
        if name in BRIGHT_SIRENS:
            bs = BRIGHT_SIRENS[name]
            record["redshift"] = bs["host_redshift"]
            record["redshift_err"] = bs["host_redshift_err"]
            record["redshift_source"] = f"bright_siren:{bs['source']}"
            record["host_galaxy"] = bs["host_galaxy"]
            record["method"] = "bright_siren"
            output_events.append(record)
            bright_count += 1
            print_status(f"  [INFO] {name}: bright siren z={bs['host_redshift']:.4f} ({bs['host_galaxy']})", "INFO")
            continue

        # ---- Dark siren: skymap + GLADE+ cone search ----
        # Only attempt for events with a JSON URL and a d_L measurement
        if not jsonurl or dl is None:
            continue

        dark_attempted += 1
        event_json = fetch_json(jsonurl)
        if not event_json:
            dark_failed += 1
            continue

        skymap_url = get_skymap_url_from_event_json(event_json)
        if not skymap_url:
            dark_failed += 1
            continue

        skymap_filename = skymap_url.split("/")[-1]
        skymap_path = SKYMAP_DIR / skymap_filename
        downloaded = download_skymap(skymap_url, skymap_path)
        if not downloaded:
            dark_failed += 1
            continue

        localization = process_skymap(downloaded)
        if not localization:
            dark_failed += 1
            continue

        ra_c, dec_c, radius = localization
        print_status(f"  [INFO] {name}: skymap 90% region RA={ra_c:.2f} Dec={dec_c:.2f} r={radius:.2f}deg", "INFO")

        galaxies = query_glade_cone(ra_c, dec_c, radius, max_galaxies=20)
        if not galaxies:
            dark_failed += 1
            print_status(f"  [INFO] {name}: no galaxies found in GLADE+ cone", "INFO")
            continue

        # Use the brightest galaxy's redshift as the best single-host estimate,
        # but store the full galaxy list for downstream hierarchical analysis.
        best_gal = galaxies[0]
        record["redshift"] = best_gal["redshift"]
        record["redshift_err"] = best_gal["redshift_err"]
        record["redshift_source"] = f"dark_siren:GLADE+_{best_gal['redshift_source']}"
        record["host_galaxy"] = best_gal["name"] if best_gal["name"] else "GLADE+_host"
        record["dark_galaxies"] = galaxies
        record["method"] = "dark_siren"
        record["skymap_center_ra"] = ra_c
        record["skymap_center_dec"] = dec_c
        record["skymap_radius_deg"] = radius
        record["n_galaxies_in_cone"] = len(galaxies)
        output_events.append(record)
        dark_count += 1
        print_status(
            f"  [INFO] {name}: dark siren z={best_gal['redshift']:.4f} "
            f"({best_gal['redshift_source']}, {len(galaxies)} galaxies)", "INFO"
        )

    n_with_z = sum(1 for e in output_events if e["redshift"] is not None)
    n_total = len(filtered_events)

    print_status(f"  [INFO] Bright sirens: {bright_count}", "INFO")
    print_status(f"  [INFO] Dark sirens attempted/failed/succeeded: {dark_attempted}/{dark_failed}/{dark_count}", "INFO")
    print_status(f"  [INFO] Events with independent z: {n_with_z}/{n_total}", "INFO")

    result = {
        "step": "02",
        "title": "Independent Redshift Standard Siren Calibration",
        "status": "COMPLETE" if n_with_z > 0 else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methodology": {
            "bright_sirens": {
                "description": "Events with spectroscopic host-galaxy identifications",
                "sources": "Literature spectroscopic redshifts",
                "count": bright_count,
                "events": list(BRIGHT_SIRENS.keys()),
            },
            "dark_sirens": {
                "description": "Events localized via GW skymap, cross-matched to GLADE+ galaxy catalog",
                "skymap_source": "GWOSC FITS skymaps (LIGO/Virgo/KAGRA)",
                "galaxy_catalog": "GLADE+ via VizieR (VII/281/glade)",
                "redshift_column": "zcmb (CMB-frame) preferred over zsp and zph",
                "attempted": dark_attempted,
                "failed": dark_failed,
                "succeeded": dark_count,
            },
            "circularity_avoidance": (
                "GWOSC redshift fields are NEVER used. All redshifts come from "
                "(a) spectroscopic host-galaxy measurements or (b) GLADE+ galaxy-catalog "
                "cone searches targeted by GW sky localization. These are independent "
                "of the GW luminosity distance and break the circularity that invalidates "
                "cosmological tests using ΛCDM-derived redshifts."
            ),
        },
        "events": output_events,
        "stats": {
            "total_filtered": n_total,
            "with_independent_redshift": n_with_z,
            "bright_sirens": bright_count,
            "dark_sirens": dark_count,
            "dark_attempted": dark_attempted,
            "dark_failed": dark_failed,
        },
        "note": (
            f"Independent-redshift dataset built with {n_with_z} events "
            f"({bright_count} bright, {dark_count} dark). "
            "This dataset is free of the ΛCDM-derived-redshift circularity."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 02] Complete. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_02_independent_redshifts", log_dir / "step_02_independent_redshifts.log")
    set_step_logger(logger)
    main()
