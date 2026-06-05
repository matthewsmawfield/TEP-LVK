#!/usr/bin/env python3
"""
TEP-LVK Step 01b — Download DESI DR1 Deep Galaxy Catalog

DESI DR1 (Data Release 1) provides ~40 million spectroscopic redshifts
with much deeper coverage than GLADE+.  This step downloads only the
HEALPix pixels that overlap GW events in our sample, extracts the
redshift-bearing galaxies, and caches a lightweight JSON catalog for
fast cone searches in Step 02.

DESI data source:
  https://data.desi.lbl.gov/public/dr1/vac/dr1/fastspecfit/iron/v3.0/catalogs/

Output:
  data/raw/desi/desi_dr1_galaxies.json   (lightweight cache)
"""

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DESI_DIR = DATA_DIR / "desi"
DESI_DIR.mkdir(parents=True, exist_ok=True)

STEP01_OUTPUT = RESULTS_DIR / "step_01_precision_filtering.json"

# DESI DR1 fastspec HEALPix file template
DESI_BASE_URL = (
    "https://data.desi.lbl.gov/public/dr1/vac/dr1/fastspecfit/iron/v3.0/catalogs/"
)

# Programs to fetch for each pixel.  Dark is deeper; bright supplements
# low-z galaxies that may be missing from dark-target selection.
PROGRAMS = ["main-dark", "main-bright"]

# Columns we need from the FITS files (DESI fastspec column names)
DESI_COLUMNS = [
    "TARGET_RA",
    "TARGET_DEC",
    "Z",
    "ZERR",
    "ZWARN",
    "SPECTYPE",
    "TARGETID",
    "FLUX_G",
    "FLUX_R",
    "FLUX_Z",
]


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def needed_healpix_pixels():
    """Return set of HEALPix nside=1 pixels required by GW events."""
    filter_data = load_json_safe(STEP01_OUTPUT)
    if not filter_data:
        print_status("  [FAIL] step_01 output not found. Run step_01 first.", "ERROR")
        return set()

    events = filter_data.get("events", {}).get("filtered_events", [])

    try:
        import healpy as hp
    except ImportError:
        print_status("  [FAIL] healpy is required for pixel calculation", "ERROR")
        return set()

    # We need skymap centers to know which pixels to download.
    # GraceDB IDs are resolved in step_02, so we use a conservative
    # all-sky approach: download pixels that cover the events'
    # approximate sky positions from the GWTC catalog jsonurl metadata.
    # For simplicity, we use a broad set: all pixels that contain any
    # event with z > 0.05 (where GLADE+ is known to be incomplete).

    pixels = set()
    for evt in events:
        z = evt.get("redshift")
        if z is None or z <= 0.05:
            continue  # low-z events, GLADE+ should be sufficient

        # Try to get approximate RA/Dec from skymap metadata if available
        # For now, use a placeholder: we'll refine in step_02
        # Instead, download ALL pixels that have any z>0.05 event.
        # With 12 pixels at nside=1, we might as well download all of them
        # to avoid missing any events.  This is ~12 files total.
        for pix in range(12):
            pixels.add(pix)

    return pixels


def download_file(url, dest_path, timeout=300):
    """Download with wget -c (resume support).  Returns True on success."""
    dest = Path(dest_path)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print_status(f"  [SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.0f} MB)", "INFO")
        return True

    print_status(f"  [DOWNLOAD] {url}", "PROCESS")
    try:
        subprocess.run(
            ["wget", "-c", "-q", "--show-progress", "-O", str(dest), url],
            check=True,
            timeout=timeout,
        )
        return True
    except subprocess.CalledProcessError as e:
        print_status(f"  [FAIL] wget failed: {e}", "ERROR")
        return False
    except subprocess.TimeoutExpired:
        print_status(f"  [FAIL] wget timed out after {timeout}s", "ERROR")
        return False
    except FileNotFoundError:
        print_status("  [FAIL] wget not found. Install wget.", "ERROR")
        return False


def extract_galaxies_from_fits(fits_path, pixel):
    """Read a DESI fastspec FITS and return list of galaxy dicts."""
    try:
        from astropy.io import fits
    except ImportError:
        print_status("  [FAIL] astropy required for FITS reading", "ERROR")
        return []

    galaxies = []
    try:
        with fits.open(fits_path, memmap=True) as hdul:
            # The fastspec data is usually in extension 1
            if len(hdul) < 2:
                print_status(f"  [WARN] {fits_path.name}: only {len(hdul)} HDUs", "WARN")
                return []
            data = hdul[1].data
            n_total = len(data)
            if n_total == 0:
                return []

            # Check available columns
            avail = set(data.columns.names)
            needed = {
                "TARGET_RA", "TARGET_DEC", "Z", "ZERR", "ZWARN",
                "SPECTYPE", "TARGETID", "FLUX_G", "FLUX_R", "FLUX_Z",
            }
            missing = needed - avail
            if missing:
                print_status(
                    f"  [WARN] {fits_path.name}: missing columns {missing}", "WARN"
                )

            # Extract rows
            # Use vectorized access for speed
            ra = data["TARGET_RA"] if "TARGET_RA" in avail else None
            dec = data["TARGET_DEC"] if "TARGET_DEC" in avail else None
            z = data["Z"] if "Z" in avail else None
            zerr = data["ZERR"] if "ZERR" in avail else None
            zwarn = data["ZWARN"] if "ZWARN" in avail else np.zeros(n_total)
            spectype = data["SPECTYPE"] if "SPECTYPE" in avail else np.full(n_total, "GALAXY")
            targetid = data["TARGETID"] if "TARGETID" in avail else np.arange(n_total)
            flux_g = data["FLUX_G"] if "FLUX_G" in avail else np.zeros(n_total)
            flux_r = data["FLUX_R"] if "FLUX_R" in avail else np.zeros(n_total)
            flux_z = data["FLUX_Z"] if "FLUX_Z" in avail else np.zeros(n_total)

            if ra is None or dec is None or z is None:
                print_status(f"  [WARN] {fits_path.name}: missing RA/DEC/Z", "WARN")
                return []

            # Filter: galaxies with good redshifts
            # ZWARN == 0 means good redshift
            # SPECTYPE == 'GALAXY' means galaxy (not QSO or STAR)
            is_galaxy = np.array([str(s).strip().upper() == "GALAXY" for s in spectype])
            good_z = (zwarn == 0) & (z > 0.001) & (z < 3.0) & is_galaxy

            idx = np.where(good_z)[0]
            print_status(
                f"  [INFO] {fits_path.name}: {len(idx)} galaxies out of {n_total} rows",
                "INFO",
            )

            for i in idx:
                # Convert fluxes to magnitudes (nanomaggies to AB mag)
                gmag = -2.5 * math.log10(flux_g[i] * 1e-9) + 22.5 if flux_g[i] > 0 else 99.0
                rmag = -2.5 * math.log10(flux_r[i] * 1e-9) + 22.5 if flux_r[i] > 0 else 99.0
                zmag = -2.5 * math.log10(flux_z[i] * 1e-9) + 22.5 if flux_z[i] > 0 else 99.0

                galaxies.append({
                    "ra_deg": float(ra[i]),
                    "dec_deg": float(dec[i]),
                    "redshift": float(z[i]),
                    "redshift_err": float(zerr[i]) if zerr is not None else 0.0005,
                    "targetid": int(targetid[i]),
                    "healpix_nside1": int(pixel),
                    "gmag": round(gmag, 3),
                    "rmag": round(rmag, 3),
                    "zmag": round(zmag, 3),
                })

    except Exception as e:
        print_status(f"  [FAIL] Error reading {fits_path.name}: {e}", "ERROR")

    return galaxies


def main():
    print_status("[STEP 01b] Downloading DESI DR1 deep galaxy catalog...", "PROCESS")

    pixels = needed_healpix_pixels()
    if not pixels:
        print_status("  [INFO] No pixels needed (all events are low-z). Skipping.", "INFO")
        sys.exit(0)

    print_status(f"  [INFO] DESI pixels to download: {sorted(pixels)}", "INFO")

    all_galaxies = []
    downloaded_files = []

    for pixel in sorted(pixels):
        for program in PROGRAMS:
            fname = f"fastspec-iron-{program}-nside1-hp{pixel:02d}.fits"
            url = DESI_BASE_URL + fname
            fits_path = DESI_DIR / fname

            if download_file(url, fits_path, timeout=1200):
                if fits_path.exists() and fits_path.stat().st_size > 1_000_000:
                    galaxies = extract_galaxies_from_fits(fits_path, pixel)
                    all_galaxies.extend(galaxies)
                    downloaded_files.append(str(fits_path))

    # Save lightweight cache
    cache_path = DESI_DIR / "desi_dr1_galaxies.json"
    cache = {
        "description": "DESI DR1 galaxy subset extracted for TEP-LVK pipeline",
        "source_url": DESI_BASE_URL,
        "pixels": sorted(pixels),
        "programs": PROGRAMS,
        "n_galaxies": len(all_galaxies),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "galaxies": all_galaxies,
    }
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)

    print_status(
        f"  [INFO] Cached {len(all_galaxies)} galaxies to {cache_path}", "INFO"
    )

    # Optionally delete large FITS files to save space (commented out by default)
    # for fp in downloaded_files:
    #     Path(fp).unlink()
    #     print_status(f"  [INFO] Deleted {Path(fp).name} to save space", "INFO")

    print_status(
        f"\n[STEP 01b] Complete. {len(all_galaxies)} galaxies cached.", "SUCCESS"
    )


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_01b_download_desi", log_dir / "step_01b_download_desi.log")
    set_step_logger(logger)
    main()
