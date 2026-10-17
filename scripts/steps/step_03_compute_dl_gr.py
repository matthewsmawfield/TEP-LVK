#!/usr/bin/env python3
"""
TEP-LVK Step 03 — Compute d_L (GR)

Extract the standard General Relativity luminosity distance
d_L^(GR) from the combined GWTC event catalog.

For events with published posterior parameters, d_L is extracted
directly from the GWOSC metadata. For events without published
parameters, the pipeline records the framework and awaits full
posterior release.
"""

import json
import sys
import time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils import error_budget as eb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_03_compute_dl_gr.json"

STEP00_OUTPUT = RESULTS_DIR / "step_00_download_gwtc5_catalog.json"
STEP01_OUTPUT = RESULTS_DIR / "step_01_precision_filtering.json"
STEP02_OUTPUT = RESULTS_DIR / "step_02_independent_redshifts.json"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def main():
    print_status("[STEP 03] Computing GR luminosity distances...", "PROCESS")

    catalog_data = load_json_safe(STEP00_OUTPUT)
    filter_data = load_json_safe(STEP01_OUTPUT)
    ind_z_data = load_json_safe(STEP02_OUTPUT)
    if not catalog_data or not filter_data:
        print_status("  [FAIL] Required step outputs not found. Run steps 00 and 01 first.", "ERROR")
        sys.exit(1)

    catalog_file = PROJECT_ROOT / "data" / "raw" / "gwtc_combined" / "gwtc_combined_catalog.json"
    raw_catalog = load_json_safe(catalog_file)
    events = raw_catalog.get("events", []) if raw_catalog else []

    # Build lookup by event name
    event_map = {e.get("event_name"): e for e in events}

    # Build lookup of independent-redshift events from step_02
    ind_events = {}
    n_ind = 0
    if ind_z_data:
        ind_events = {e.get("event_name"): e for e in ind_z_data.get("events", [])}
        n_ind = len(ind_events)

    use_fallback = n_ind == 0
    if use_fallback:
        print_status(
            "  [WARN] Step 02 has no independent redshifts. Falling back to GWOSC catalog redshifts.",
            "ERROR",
        )

    # Process filtered events
    filtered = filter_data.get("events", {}).get("filtered_events", [])
    events_dl = []
    events_with_dl = 0
    events_without_dl = 0

    for evt in filtered:
        name = evt.get("event_name")
        raw = event_map.get(name, {})
        ind = ind_events.get(name, {})

        dl = raw.get("luminosity_distance")
        dl_lower = raw.get("luminosity_distance_lower")
        dl_upper = raw.get("luminosity_distance_upper")

        # Use INDEPENDENT redshift from step_02; fall back to catalog only if step_02 is empty
        if ind.get("redshift") is not None:
            z = ind.get("redshift")
            z_err = ind.get("redshift_err")
            z_source = ind.get("redshift_source")
            method = ind.get("method")
            quality = ind.get("quality")
            host_galaxy = ind.get("host_galaxy")
        elif use_fallback:
            z = raw.get("redshift")
            z_err = raw.get("redshift_err")
            z_source = "GWOSC_CIRCULAR_FALLBACK_CATALOG_REDSHIFT" if z is not None else None
            method = None
            quality = None
            host_galaxy = None
            if z is not None:
                print_status(
                    f"  [CRITICAL] {name}: USING GWOSC CIRCULAR REDSHIFT FALLBACK. "
                    "This value is cosmology-derived and must NOT enter the H0 fit.",
                    "ERROR",
                )
        else:
            z = None
            z_err = None
            z_source = None
            method = None
            quality = None
            host_galaxy = None

        # Per-event fractional distance uncertainty from GWOSC bounds.
        # GWOSC returns lower/upper as SIGNED deviations from the median
        # (lower is negative). Store the asymmetry for split-normal use.
        frac_lo, frac_hi = eb.asymmetric_fracs(dl, dl_lower, dl_upper)
        if frac_lo is not None and frac_hi is not None:
            frac_uncertainty = (frac_lo + frac_hi) / 2.0
        else:
            frac_uncertainty = 0.15  # literature default

        events_dl.append({
            "event_name": name,
            "commonName": evt.get("commonName"),
            "GPS": evt.get("GPS"),
            "snr": evt.get("snr"),
            "d_L_Mpc": dl,
            "d_L_lower_Mpc": dl_lower,
            "d_L_upper_Mpc": dl_upper,
            "d_L_frac_uncertainty": frac_uncertainty,
            "d_L_frac_lower": frac_lo,
            "d_L_frac_upper": frac_hi,
            "redshift": z,
            "redshift_err": z_err,
            "redshift_source": z_source,
            "redshift_posterior": ind.get("redshift_posterior") if ind else None,
            "redshift_posterior_sky": ind.get("redshift_posterior_sky") if ind else None,
            "method": method,
            "quality": quality,
            "host_galaxy": host_galaxy,
            "has_complete_posterior": dl is not None and z is not None,
        })

        if dl is not None:
            events_with_dl += 1
        else:
            events_without_dl += 1

    # Include step_02 events not in step_01 filtered list (e.g., bright sirens)
    filtered_names = {evt.get("event_name") for evt in filtered}
    for name, ind in ind_events.items():
        if name in filtered_names or not name:
            continue
        dl = ind.get("d_L_Mpc")
        dl_lower = ind.get("d_L_lower_Mpc")
        dl_upper = ind.get("d_L_upper_Mpc")
        frac_lo, frac_hi = eb.asymmetric_fracs(dl, dl_lower, dl_upper)
        if frac_lo is not None and frac_hi is not None:
            frac_uncertainty = (frac_lo + frac_hi) / 2.0
        else:
            frac_uncertainty = 0.15

        events_dl.append({
            "event_name": name,
            "commonName": ind.get("commonName"),
            "GPS": ind.get("GPS"),
            "snr": ind.get("snr"),
            "d_L_Mpc": dl,
            "d_L_lower_Mpc": dl_lower,
            "d_L_upper_Mpc": dl_upper,
            "d_L_frac_uncertainty": frac_uncertainty,
            "d_L_frac_lower": frac_lo,
            "d_L_frac_upper": frac_hi,
            "redshift": ind.get("redshift"),
            "redshift_err": ind.get("redshift_err"),
            "redshift_source": ind.get("redshift_source"),
            "redshift_posterior": ind.get("redshift_posterior"),
            "redshift_posterior_sky": ind.get("redshift_posterior_sky"),
            "method": ind.get("method"),
            "quality": ind.get("quality"),
            "host_galaxy": ind.get("host_galaxy"),
            "has_complete_posterior": dl is not None and ind.get("redshift") is not None,
        })
        if dl is not None:
            events_with_dl += 1
        else:
            events_without_dl += 1

    n_with_z = sum(1 for e in events_dl if e["redshift"] is not None)
    from scripts.utils.canonical_radiation import redshift_provenance
    provenance_counts = {}
    for event in events_dl:
        category = redshift_provenance(event)
        provenance_counts[category] = provenance_counts.get(category, 0) + 1
    n_external = (provenance_counts.get("independent_bright_siren", 0)
                  + provenance_counts.get("host_catalog_requires_joint_likelihood", 0))

    print_status(f"  [INFO] Filtered events: {len(filtered)}", "INFO")
    print_status(f"  [INFO] Events with d_L: {events_with_dl}", "INFO")
    print_status(f"  [INFO] Events without d_L: {events_without_dl}", "INFO")
    print_status(f"  [INFO] Events with redshift: {n_with_z}; external-redshift sources: {n_external}", "INFO")

    if events_with_dl == 0:
        status = "PARTIAL"
        note = (
            "GR distance extraction framework established. "
            f"{len(filtered)} events passed filtering but combined GWTC "
            "detailed posterior parameters (d_L, redshift) not yet "
            "published in the public API for all events. Pipeline ready for full "
            "posterior release."
        )
    else:
        status = "COMPLETE"
        note = (
            f"Extracted d_L for {events_with_dl} of {len(filtered)} filtered events. "
            f"{n_external} events have external-redshift sources from step 02. "
            "Host-catalog candidates still require a joint host/distance likelihood; "
            "the remaining point redshifts must not be counted as independent sirens."
        )

    result = {
        "step": "03",
        "title": "Compute d_L (GR)",
        "status": status,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "Extract luminosity distance d_L from combined GWTC GWOSC metadata. "
            "Redshifts are taken from step_02 (independent sources: bright sirens + "
            "GLADE+/DESI DR1 dark sirens) when available; GWOSC catalog redshifts "
            "are used only as a fallback with a circularity caveat."
        ),
        "events": events_dl,
        "stats": {
            "filtered_events": len(filtered),
            "with_dl": events_with_dl,
            "without_dl": events_without_dl,
            "with_redshift": n_with_z,
            "with_independent_redshift": n_external,
            "redshift_provenance_counts": provenance_counts,
        },
        "note": note,
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 03] {status}. Output written to {OUTPUT}", "PROCESS")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_03_compute_dl_gr", log_dir / "step_03_compute_dl_gr.log")
    set_step_logger(logger)
    main()
