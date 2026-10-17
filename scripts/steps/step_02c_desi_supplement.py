#!/usr/bin/env python3
"""
TEP-LVK Step 02c — DESI DR1 supplement to dark-siren host pools

Step 02 ran before the DESI cache existed, so every dark-siren host pool
contains GLADE+ only.  Rather than repeating the multi-hour VizieR cone
search, this step merges DESI DR1 spectroscopic candidates into the
stored `dark_galaxies` pools and rebuilds both posteriors (distance-
weighted and sky-only control) with the same ranking machinery used in
step 02.  The step_02 output JSON is updated in place (a .bak copy is
kept), so all downstream steps pick up the deeper catalog on rerun.
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts import dark_siren as ds
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
SKYMAP_DIR = DATA_DIR / "skymaps"

STEP02_OUTPUT = RESULTS_DIR / "step_02_independent_redshifts.json"
SKYMAP_MAPPING = DATA_DIR / "skymap_event_mapping.json"
DESI_CACHE = DATA_DIR / "desi" / "desi_dr1_galaxies.npz"
MAX_POSTERIOR_GALS = 200


def load_json_safe(path):
    if not Path(path).exists():
        return None
    with open(path) as f:
        return json.load(f)


def get_gracedb_id(event_name, mapping):
    sid = mapping.get(event_name) or mapping.get(event_name.split("-v")[0])
    return sid


def find_skymap(gracedb_id):
    import glob
    for pat in (str(SKYMAP_DIR / f"{gracedb_id}*"),
                str(DATA_DIR / "skymaps" / f"{gracedb_id}*")):
        fs = glob.glob(pat)
        if fs:
            return fs[0]
    return None


def main():
    print_status("[STEP 02c] Supplementing host pools with DESI DR1...", "PROCESS")

    if not DESI_CACHE.exists():
        print_status("  [FAIL] DESI cache missing; run step_01b first", "ERROR")
        sys.exit(1)

    cat = ds._load_desi_cache(DESI_CACHE)
    if cat is None:
        print_status("  [FAIL] DESI cache unreadable", "ERROR")
        sys.exit(1)
    print_status(f"  [INFO] DESI cache: {len(cat['redshift'])} galaxies", "INFO")

    step02 = load_json_safe(STEP02_OUTPUT)
    mapping = load_json_safe(SKYMAP_MAPPING) or {}
    if not step02 or "events" not in step02:
        print_status("  [FAIL] step_02 output missing", "ERROR")
        sys.exit(1)
    gwtc = load_json_safe(DATA_DIR / "gwtc_combined" / "gwtc_combined_catalog.json") or {}
    gwosc_z = {}
    for e in gwtc.get("events", []):
        for k in (e.get("event_name"), e.get("commonName")):
            if k and e.get("redshift"):
                gwosc_z[k] = e["redshift"]

    dl_lcdm_func = lambda z: tep_cosmo.luminosity_distance_lcdm(z, H0=70.0)

    events = step02["events"]
    n_supp = 0
    n_skipped = 0
    stats = {"desi_added": [], "pool_final": []}

    for rec in events:
        name = rec.get("event_name")
        if rec.get("method") != "dark_siren" or not rec.get("dark_galaxies"):
            continue
        if rec.get("desi_supplemented"):
            continue  # idempotent

        sid = get_gracedb_id(name, mapping)
        if not sid:
            n_skipped += 1
            continue
        skymap_path = find_skymap(sid)
        if not skymap_path:
            n_skipped += 1
            continue
        skymap_dict = ds.read_skymap(skymap_path)
        dl_gw = rec.get("d_L_Mpc")

        # DESI candidates: nside=64 region-pixel lookup covering the 95%
        # credible region; the exact in-region mask is applied inside the
        # query on the array side (edge overshoot of the nside=64 tiling).
        region_pix = ds.region_pixels_nside64(skymap_dict, target_prob=0.95)
        thr95 = ds.region_prob_threshold(skymap_dict, target_prob=0.95)
        desi_all = ds.query_desi_region(
            DESI_CACHE, region_pix,
            skymap_dict=skymap_dict, region_thr=thr95)

        if dl_gw:
            # Broad distance sanity gate, vectorised (LUT) so million-row
            # DESI pools don't pay per-galaxy quadrature.
            zz = np.array(
                [g.get("redshift") or np.nan for g in desi_all])
            dl_arr = ds.dl_lut(zz, dl_lcdm_func)
            ratio = dl_arr / dl_gw
            keep = np.isfinite(ratio) & (ratio >= 0.1) & (ratio <= 10.0)
            gated = []
            for gal, dl_gal, k in zip(desi_all, dl_arr, keep):
                if k:
                    gal["dl_lcdm"] = float(dl_gal)
                    gated.append(gal)
            desi_all = gated

        existing_names = {g.get("name") for g in rec["dark_galaxies"]}
        added = [g for g in desi_all if g["name"] not in existing_names]
        # Positional dedup (~3.6"): a DESI spectroscopic redshift replaces
        # a GLADE+ (often photometric) entry at the same position.
        desi_cells = {
            (round(g["ra_deg"], 3), round(g["dec_deg"], 3))
            for g in added
        }
        kept = [
            g for g in rec["dark_galaxies"]
            if (round(g.get("ra_deg", 0.0), 3),
                round(g.get("dec_deg", 0.0), 3)) not in desi_cells
        ]
        galaxies = kept + added

        if not galaxies:
            n_skipped += 1
            continue

        ranked = ds.rank_host_candidates(galaxies, skymap_dict, dl_lcdm_func)
        if not ranked:
            n_skipped += 1
            continue

        posterior = [
            {
                "redshift": g["redshift"],
                "redshift_err": g.get("redshift_err"),
                "weight": g["posterior_weight"],
                "name": g["name"],
                "ra_deg": g.get("ra_deg"),
                "dec_deg": g.get("dec_deg"),
                "dl_consistency_ratio": g.get("dl_consistency_ratio"),
                "dl_consistency_sigma": g.get("dl_consistency_sigma"),
                "posterior_prob": g.get("posterior_prob"),
            }
            for g in ranked[:MAX_POSTERIOR_GALS]
        ]
        ranked_sky = ds.rank_host_candidates(
            galaxies, skymap_dict, dl_lcdm_func, use_distance=False
        )
        posterior_sky = [
            {
                "redshift": g["redshift"],
                "redshift_err": g.get("redshift_err"),
                "weight": g["posterior_weight"],
                "name": g.get("name"),
                "ra_deg": g.get("ra_deg"),
                "dec_deg": g.get("dec_deg"),
            }
            for g in ranked_sky[:MAX_POSTERIOR_GALS]
        ]

        best = ranked[0]
        dl_ratio = best.get("dl_consistency_ratio")
        src = best.get("catalog") or (
            "DESI" if str(best["name"]).startswith("DESI") else "GLADE+")
        good_host = dl_ratio is not None and 0.5 <= dl_ratio <= 2.0
        # Mirror step_02's quality semantics: a failing best host drops to
        # the GWOSC-fallback redshift (posterior cleared, as in step_02)
        # or 'poor' when no fallback exists.  Conversely, a fallback/poor
        # event that gains a consistent DESI host is promoted back to
        # 'independent'.
        if not good_host and rec.get("quality") == "independent":
            gz = gwosc_z.get(name)
            if gz:
                rec["quality"] = "fallback"
                rec["redshift"] = float(gz)
                rec["redshift_err"] = 0.05 * float(gz)
                rec["redshift_source"] = "dark_siren:GWOSC_fallback"
                rec["redshift_posterior"] = None
                rec["gwosc_fallback_z"] = float(gz)
            else:
                rec["quality"] = "poor"
        if good_host and rec.get("quality") in ("fallback", "poor"):
            rec["quality"] = "independent"
            rec.pop("gwosc_fallback_z", None)
        if good_host or rec.get("quality") != "fallback":
            rec["redshift"] = best["redshift"]
            rec["redshift_err"] = best.get("redshift_err")
            rec["redshift_source"] = f"dark_siren:{src}_{best.get('redshift_source', '')}"
            rec["redshift_posterior"] = posterior
        rec["host_galaxy"] = best["name"]
        rec["redshift_posterior_sky"] = posterior_sky
        rec["dark_galaxies"] = ds.cap_galaxies_by_sky(
            galaxies, skymap_dict, 5000)
        rec["n_galaxies_in_cone"] = len(galaxies)
        rec["n_desi_in_pool"] = len(added)
        rec["desi_supplemented"] = True
        rec["host_posterior_prob"] = best.get("posterior_prob")
        rec["host_posterior_rank"] = best.get("posterior_rank")
        rec["host_posterior_ratio"] = best.get("posterior_ratio")
        rec["host_dl_consistency_ratio"] = dl_ratio
        rec["host_dl_consistency_sigma"] = best.get("dl_consistency_sigma")
        n_supp += 1
        stats["desi_added"].append(len(added))
        stats["pool_final"].append(len(galaxies))
        print_status(
            f"  [INFO] {name}: +{len(added)} DESI -> {len(galaxies)} pool, "
            f"best z={best['redshift']:.4f} ({src})", "INFO"
        )

    if n_supp == 0 and not any(e.get("desi_supplemented") for e in events):
        print_status("  [WARN] no events supplemented", "WARN")

    # Update provenance
    meta = step02.setdefault("metadata", {})
    meta["desi_supplemented_utc"] = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["desi_cache"] = str(DESI_CACHE)
    meta["n_events_desi_supplemented"] = int(
        sum(1 for e in events if e.get("desi_supplemented")))

    bak = STEP02_OUTPUT.with_suffix(".json.bak")
    if not bak.exists():
        shutil.copy2(STEP02_OUTPUT, bak)
    with open(STEP02_OUTPUT, "w") as f:
        json.dump(step02, f)

    if stats["desi_added"]:
        print_status(
            f"  [INFO] supplemented {n_supp} events: median +"
            f"{int(np.median(stats['desi_added']))} DESI gals "
            f"(median pool {int(np.median(stats['pool_final']))}), "
            f"skipped {n_skipped}", "INFO"
        )

    summary = {
        "step": "02c",
        "title": "DESI DR1 Supplement to Dark-Siren Host Pools",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "desi_cache": str(DESI_CACHE),
        "n_events_supplemented": int(n_supp),
        "n_events_skipped": int(n_skipped),
        "desi_added_per_event": stats["desi_added"],
        "pool_size_after": stats["pool_final"],
        "output": str(STEP02_OUTPUT),
    }
    with open(RESULTS_DIR / "step_02c_desi_supplement.json", "w") as f:
        json.dump(summary, f, indent=2)

    print_status("[STEP 02c] COMPLETE", "INFO")


if __name__ == "__main__":
    set_step_logger(TEPLogger("step_02c_desi_supplement"))
    main()
