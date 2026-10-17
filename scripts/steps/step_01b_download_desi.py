#!/usr/bin/env python3
"""
TEP-LVK Step 01b — Download DESI DR1 Deep Galaxy Catalog

DESI DR1 (Data Release 1) provides ~25 million spectroscopic redshifts
with much deeper coverage than GLADE+ at z > 0.3.  Rather than the
per-HEALPix fastspec tiles (~68 GB for the full sky, which is what the
event union covers), this step downloads the two zcatalog monoliths
(one at a time), extracts the redshift-bearing galaxies, and caches a
compact columnar catalog for fast cone searches in Step 02.

DESI data source:
  https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/
  zpix-main-dark.fits   (~11 GB, 12.8M rows)
  zpix-main-bright.fits (~9 GB)

Output:
  data/raw/desi/desi_dr1_galaxies.npz    (columnar cache, nside=64 indexed)
  data/raw/desi/desi_dr1_galaxies.json   (metadata + provenance)
"""

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DESI_DIR = DATA_DIR / "desi"
DESI_DIR.mkdir(parents=True, exist_ok=True)

ZCAT_BASE_URL = (
    "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/"
)

# zcatalog monoliths per program.  Downloaded and deleted one at a time
# so peak disk usage stays at a single file (~9-11 GB).
PROGRAMS = ["main-dark", "main-bright"]

NPZ_CACHE = DESI_DIR / "desi_dr1_galaxies.npz"
JSON_META = DESI_DIR / "desi_dr1_galaxies.json"
LEGACY_JSON = DESI_DIR / "desi_dr1_galaxies_rows.json"

Z_MIN, Z_MAX = 0.001, 3.0


def remote_content_length(url):
    """Return the remote file size in bytes, or None if unavailable."""
    try:
        out = subprocess.run(
            ["curl", "-fsSIL", url], check=True,
            capture_output=True, text=True, timeout=60,
        ).stdout
        for line in out.splitlines():
            if line.lower().startswith("content-length:"):
                return int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return None


def fits_complete(path, url):
    """A leftover partial download must not be treated as a full FITS."""
    size = remote_content_length(url)
    p = Path(path)
    if size is None:
        return p.exists() and p.stat().st_size > 1_000_000
    return p.exists() and p.stat().st_size == size


def download_file(url, dest_path, timeout=None):
    """Download with curl (resume support).  Returns True on success."""
    dest = Path(dest_path)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print_status(f"  [DOWNLOAD] {url}", "PROCESS")
    t0 = time.time()
    try:
        subprocess.run(
            ["curl", "-fSL", "-C", "-", "-o", str(tmp), url],
            check=True,
        )
        tmp.rename(dest)
        dt = time.time() - t0
        print_status(
            f"  [DONE] {dest.name}: {dest.stat().st_size / 1e9:.2f} GB "
            f"in {dt / 60:.1f} min ({dest.stat().st_size / dt / 1e6:.1f} MB/s)",
            "INFO",
        )
        return True
    except subprocess.CalledProcessError as e:
        print_status(f"  [FAIL] curl failed: {e}", "ERROR")
        return False
    except FileNotFoundError:
        print_status("  [FAIL] curl not found", "ERROR")
        return False


def extract_galaxies_from_fits(fits_path, program):
    """Read a zcatalog FITS and return columnar dict of good galaxies."""
    from astropy.io import fits

    galaxies = {
        "ra_deg": [], "dec_deg": [], "redshift": [], "redshift_err": [],
        "targetid": [], "healpix": [], "rmag": [], "program": [],
    }
    with fits.open(fits_path, memmap=True) as hdul:
        data = None
        for hdu in hdul:
            if hdu.name == "ZCATALOG":
                data = hdu.data
                break
        if data is None and len(hdul) > 1:
            data = hdul[1].data
        if data is None or len(data) == 0:
            print_status(f"  [WARN] {fits_path.name}: no ZCATALOG rows", "WARN")
            return galaxies

        avail = set(data.columns.names)
        z = np.asarray(data["Z"], dtype=float)
        zerr = np.asarray(data["ZERR"], dtype=float) if "ZERR" in avail else np.zeros(len(z))
        zwarn = np.asarray(data["ZWARN"], dtype=int) if "ZWARN" in avail else np.zeros(len(z), dtype=int)
        if "SPECTYPE" in avail:
            spectype = np.char.upper(
                np.char.strip(np.asarray(data["SPECTYPE"]).astype(str)))
        else:
            spectype = np.full(len(z), "GALAXY")

        good = (zwarn == 0) & (z > Z_MIN) & (z < Z_MAX) & (spectype == "GALAXY")
        idx = np.where(good)[0]
        print_status(
            f"  [INFO] {fits_path.name}: {len(idx)} good galaxies / {len(z)} rows",
            "INFO",
        )

        ra = data["TARGET_RA"][idx].astype(np.float64)
        dec = data["TARGET_DEC"][idx].astype(np.float64)
        zz = z[idx]
        ze = zerr[idx]
        tid = np.asarray(data["TARGETID"], dtype=np.int64)[idx] if "TARGETID" in avail else np.arange(len(idx))
        hpix = np.asarray(data["HEALPIX"], dtype=np.int64)[idx] if "HEALPIX" in avail else np.full(len(idx), -1)
        if "FLUX_R" in avail:
            fr = np.asarray(data["FLUX_R"], dtype=float)[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                rmag = np.where(fr > 0, -2.5 * np.log10(fr * 1e-9) + 22.5, 99.0)
        else:
            rmag = np.full(len(idx), 99.0)

        galaxies["ra_deg"] = ra
        galaxies["dec_deg"] = dec
        galaxies["redshift"] = zz
        galaxies["redshift_err"] = ze
        galaxies["targetid"] = tid
        galaxies["healpix"] = hpix
        galaxies["rmag"] = rmag
        galaxies["program"] = np.full(len(idx), program)
    return galaxies


def main():
    print_status("[STEP 01b] Downloading DESI DR1 deep galaxy catalog...", "PROCESS")

    if NPZ_CACHE.exists():
        try:
            arr = np.load(NPZ_CACHE, allow_pickle=False)
            n = len(arr["redshift"])
            print_status(f"  [SKIP] cache already exists ({n} galaxies)", "INFO")
        except Exception:
            pass
        else:
            print_status("[STEP 01b] COMPLETE", "INFO")
            return

    parts = {k: [] for k in
             ("ra_deg", "dec_deg", "redshift", "redshift_err",
              "targetid", "healpix", "rmag", "program")}
    downloaded = []

    for program in PROGRAMS:
        fname = f"zpix-{program}.fits"
        url = ZCAT_BASE_URL + fname
        fits_path = DESI_DIR / fname
        part_path = DESI_DIR / f"desi_part_{program}.npz"

        if part_path.exists():
            # Extraction already persisted for this program.
            g = {k: v for k, v in
                 np.load(part_path, allow_pickle=False).items()}
            for k in parts:
                parts[k].append(g[k])
            downloaded.append(fname)
            continue

        if not fits_complete(fits_path, url):
            if not download_file(url, fits_path):
                continue
            if not fits_complete(fits_path, url):
                print_status(
                    f"  [WARN] {fname}: still downloading or incomplete; "
                    "re-run this step when it finishes", "WARN")
                continue

        g = extract_galaxies_from_fits(fits_path, program)
        if len(g["redshift"]) == 0:
            print_status(f"  [FAIL] {fname}: no good galaxies extracted",
                         "ERROR")
            continue
        # Persist per-program part so a later rerun (after the other
        # monolith finishes) doesn't re-download this file.
        np.savez_compressed(
            part_path,
            **{k: np.asarray(v) for k, v in g.items()})
        for k in parts:
            parts[k].append(g[k])
        downloaded.append(fname)
        # Free the disk for the next monolith.
        try:
            fits_path.unlink()
        except Exception:
            pass
        (fits_path.parent / (fits_path.name + ".part")).unlink(missing_ok=True)

    missing_programs = [p for p in PROGRAMS
                        if f"zpix-{p}.fits" not in downloaded]
    if missing_programs:
        print_status(
            f"  [WARN] cache NOT built — missing: {missing_programs}; "
            "extracted parts are cached for the next run", "WARN")
        sys.exit(1)

    if not downloaded:
        print_status("  [FAIL] no DESI files downloaded", "ERROR")
        sys.exit(1)

    cat = {k: np.concatenate(v) for k, v in parts.items() if v}
    n = len(cat["redshift"])

    # nside=64 RING-order index for fast cone/region searches.  DESI's own
    # HEALPIX column uses the nested scheme, so it is always recomputed
    # here to keep a single convention throughout the cache and queries.
    import healpy as hp
    theta = np.radians(90.0 - cat["dec_deg"])
    phi = np.radians(cat["ra_deg"])
    cat["healpix"] = hp.ang2pix(64, theta, phi, nest=False)
    order = np.argsort(cat["healpix"], kind="stable")
    for k in cat:
        if k != "program":
            cat[k] = cat[k][order]
    cat["program"] = cat["program"][order]

    # healpix -> row-range index
    uniq, starts, counts = np.unique(cat["healpix"], return_index=True, return_counts=True)
    cat["_hpix"] = uniq
    cat["_hpix_start"] = starts
    cat["_hpix_count"] = counts

    np.savez_compressed(NPZ_CACHE, **cat)

    z = cat["redshift"]
    meta = {
        "description": "DESI DR1 zcatalog galaxy subset for TEP-LVK",
        "source_url": ZCAT_BASE_URL,
        "files": downloaded,
        "programs_included": [f.replace("zpix-", "").replace(".fits", "")
                              for f in downloaded],
        "n_galaxies": int(n),
        "z_min": float(z.min()),
        "z_max": float(z.max()),
        "z_median": float(np.median(z)),
        "n_high_z_gt04": int((z > 0.4).sum()),
        "columns": ["ra_deg", "dec_deg", "redshift", "redshift_err",
                    "targetid", "healpix", "rmag", "program"],
        "selection": "SPECTYPE==GALAXY, ZWARN==0, 0.001<Z<3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(JSON_META, "w") as f:
        json.dump(meta, f, indent=2)

    # Remove any legacy empty cache that would shadow the npz
    if LEGACY_JSON.exists():
        LEGACY_JSON.unlink()

    print_status(
        f"  [INFO] cached {n} DESI galaxies "
        f"(median z={meta['z_median']:.3f}, {meta['n_high_z_gt04']} at z>0.4)",
        "INFO",
    )
    print_status("[STEP 01b] COMPLETE", "INFO")


if __name__ == "__main__":
    set_step_logger(TEPLogger("step_01b_download_desi"))
    main()
