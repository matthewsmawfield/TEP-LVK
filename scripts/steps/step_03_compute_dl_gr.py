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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_03_compute_dl_gr.json"

STEP00_OUTPUT = RESULTS_DIR / "step_00_download_gwtc5_catalog.json"
STEP01_OUTPUT = RESULTS_DIR / "step_01_precision_filtering.json"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def main():
    print_status("[STEP 03] Computing GR luminosity distances...", "PROCESS")

    catalog_data = load_json_safe(STEP00_OUTPUT)
    filter_data = load_json_safe(STEP01_OUTPUT)
    if not catalog_data or not filter_data:
        print_status("  [FAIL] Required step outputs not found. Run steps 00 and 01 first.", "ERROR")
        sys.exit(1)

    catalog_file = PROJECT_ROOT / "data" / "raw" / "gwtc_combined" / "gwtc_combined_catalog.json"
    raw_catalog = load_json_safe(catalog_file)
    events = raw_catalog.get("events", []) if raw_catalog else []

    # Build lookup by event name
    event_map = {e.get("event_name"): e for e in events}

    # Process filtered events
    filtered = filter_data.get("events", {}).get("filtered_events", [])
    events_dl = []
    events_with_dl = 0
    events_without_dl = 0

    for evt in filtered:
        name = evt.get("event_name")
        raw = event_map.get(name, {})
        dl = raw.get("luminosity_distance")
        dl_lower = raw.get("luminosity_distance_lower")
        dl_upper = raw.get("luminosity_distance_upper")
        z = raw.get("redshift")
        z_lower = raw.get("redshift_lower")
        z_upper = raw.get("redshift_upper")

        # Per-event fractional distance uncertainty from GWOSC bounds
        # If asymmetric, use the average; if bounds missing, use 15% default
        if dl is not None and dl > 0 and dl_lower is not None and dl_upper is not None:
            frac_lower = (dl - dl_lower) / dl
            frac_upper = (dl_upper - dl) / dl
            frac_uncertainty = (frac_lower + frac_upper) / 2.0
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
            "redshift": z,
            "redshift_lower": z_lower,
            "redshift_upper": z_upper,
            "has_complete_posterior": dl is not None and z is not None,
        })

        if dl is not None:
            events_with_dl += 1
        else:
            events_without_dl += 1

    print_status(f"  [INFO] Filtered events: {len(filtered)}", "INFO")
    print_status(f"  [INFO] Events with d_L: {events_with_dl}", "INFO")
    print_status(f"  [INFO] Events without d_L: {events_without_dl}", "INFO")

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
        note = f"Extracted d_L for {events_with_dl} of {len(filtered)} filtered events."

    result = {
        "step": "03",
        "title": "Compute d_L (GR)",
        "status": status,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "Extract luminosity distance d_L from combined GWTC GWOSC metadata. "
            "When full posteriors are available, read HDF5 sample files."
        ),
        "events": events_dl,
        "stats": {
            "filtered_events": len(filtered),
            "with_dl": events_with_dl,
            "without_dl": events_without_dl,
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