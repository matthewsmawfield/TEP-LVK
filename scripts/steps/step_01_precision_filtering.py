#!/usr/bin/env python3
"""
TEP-LVK Step 01 — Precision Filtering

Filter the combined GWTC event list to a high-confidence subset based on
available metadata (SNR, FAR, p_astro).

Locked thresholds from 2025 parameterization.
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

OUTPUT = RESULTS_DIR / "step_01_precision_filtering.json"

STEP00_OUTPUT = RESULTS_DIR / "step_00_download_gwtc5_catalog.json"

# Filtering thresholds
# SNR > 12 matches Abbott et al. (2023) standard siren cosmology sample.
# The conservative SNR > 15 used in early analyses is relaxed here to
# maximise the event sample for the TEP distance-redshift test.
SNR_THRESHOLD = 12.0
FAR_THRESHOLD = 1.0  # per year
P_ASTRO_THRESHOLD = 0.9

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def main():
    print_status("[STEP 01] Applying precision filtering to combined GWTC events...", "PROCESS")

    catalog_data = load_json_safe(STEP00_OUTPUT)
    if not catalog_data:
        print_status("  [FAIL] Step 00 output not found. Run step 00 first.", "ERROR")
        sys.exit(1)

    combined_stats = catalog_data.get("combined_stats", {})
    total_events = combined_stats.get("total_unique_events", 0)
    events_with_snr = combined_stats.get("events_with_snr", 0)

    # Load the raw event catalog
    catalog_file = PROJECT_ROOT / "data" / "raw" / "gwtc_combined" / "gwtc_combined_catalog.json"
    raw_catalog = load_json_safe(catalog_file)
    events = raw_catalog.get("events", []) if raw_catalog else []

    # Apply filters on available metadata
    filtered = []
    rejected = {"low_snr": 0, "high_far": 0, "low_pastro": 0, "missing_snr": 0}

    for evt in events:
        snr = evt.get("network_matched_filter_snr")
        far = evt.get("far")
        pastro = evt.get("p_astro")

        if snr is None:
            rejected["missing_snr"] += 1
            continue
        if snr < SNR_THRESHOLD:
            rejected["low_snr"] += 1
            continue
        if far is not None and far > FAR_THRESHOLD:
            rejected["high_far"] += 1
            continue
        if pastro is not None and pastro < P_ASTRO_THRESHOLD:
            rejected["low_pastro"] += 1
            continue

        filtered.append({
            "event_name": evt.get("event_name"),
            "commonName": evt.get("commonName"),
            "GPS": evt.get("GPS"),
            "snr": snr,
            "far": far,
            "p_astro": pastro,
            "has_dl": evt.get("luminosity_distance") is not None,
            "has_redshift": evt.get("redshift") is not None,
        })

    print_status(f"  [INFO] Total events: {total_events}", "INFO")
    print_status(f"  [INFO] Events with SNR data: {events_with_snr}", "INFO")
    print_status(f"  [INFO] Passed filters: {len(filtered)}", "INFO")
    print_status(f"  [INFO] Rejected: {rejected}", "INFO")

    result = {
        "step": "01",
        "title": "Precision Filtering",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "filters": {
            "snr_min": SNR_THRESHOLD,
            "far_max_per_yr": FAR_THRESHOLD,
            "p_astro_min": P_ASTRO_THRESHOLD,
            "note": "Filtering thresholds for high-confidence events",
        },
        "events": {
            "total": total_events,
            "with_snr": events_with_snr,
            "passed_filters": len(filtered),
            "rejected_breakdown": rejected,
            "filtered_events": filtered,
        },
        "note": (
            f"Applied SNR > {SNR_THRESHOLD}, FAR < {FAR_THRESHOLD}/yr, "
            f"p_astro > {P_ASTRO_THRESHOLD} to {total_events} combined GWTC events. "
            f"{len(filtered)} events passed."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 01] Complete. Output written to {OUTPUT}", "SUCCESS")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_01_precision_filtering", log_dir / "step_01_precision_filtering.log")
    set_step_logger(logger)
    main()