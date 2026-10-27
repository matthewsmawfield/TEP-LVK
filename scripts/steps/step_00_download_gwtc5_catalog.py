#!/usr/bin/env python3
"""
TEP-LVK Step 00 — Download Combined GWTC Catalogs

Query the Gravitational Wave Open Science Center (GWOSC) for multiple
event catalogs (GWTC-1, GWTC-2, GWTC-3, GWTC-5.0) and merge them into
a single combined event list. Deduplication is performed by commonName,
with later catalogs taking precedence (updated parameter estimates).

Data sources:
- GWOSC: https://gwosc.org/
- GWTC-1: https://gwosc.org/eventapi/json/GWTC-1-confident/
- GWTC-2: https://gwosc.org/eventapi/json/GWTC-2/
- GWTC-3: https://gwosc.org/eventapi/json/GWTC-3-confident/
- GWTC-5.0: https://gwosc.org/eventapi/json/GWTC-5.0/

All data is real, publicly available, and reproducibly downloaded.
No synthetic or fabricated data is used.
"""

import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "gwtc_combined"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_00_download_gwtc5_catalog.json"

# Catalog priority for deduplication: higher index = preferred
# GWTC-5.0 supersedes GWTC-4.x; O4_Discovery_Papers may contain events
# not yet in any formal catalog (post-GWTC-5.0 cutoff).
CATALOGS = [
    ("GWTC-1-confident", "https://gwosc.org/eventapi/json/GWTC-1-confident/"),
    ("GWTC-2", "https://gwosc.org/eventapi/json/GWTC-2/"),
    ("GWTC-3-confident", "https://gwosc.org/eventapi/json/GWTC-3-confident/"),
    ("GWTC-4.0", "https://gwosc.org/eventapi/json/GWTC-4.0/"),
    ("GWTC-4.1", "https://gwosc.org/eventapi/json/GWTC-4.1/"),
    ("GWTC-5.0", "https://gwosc.org/eventapi/json/GWTC-5.0/"),
    ("O4_Discovery_Papers", "https://gwosc.org/eventapi/json/O4_Discovery_Papers/"),
]

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch_catalog_events(catalog_name, url):
    """Fetch event list from a single GWOSC catalog."""
    try:
        req = Request(url, headers={"User-Agent": "TEP-LVK-pipeline/0.1"})
        with urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data.get("events", {})
    except Exception as e:
        print_status(f"  [WARN] Failed to fetch {catalog_name}: {e}", "ERROR")
        return {}

def extract_event_params(event_data):
    """Extract available parameters from GWOSC event metadata."""
    return {
        "commonName": event_data.get("commonName"),
        "GPS": event_data.get("GPS"),
        "network_matched_filter_snr": event_data.get("network_matched_filter_snr"),
        "network_matched_filter_snr_lower": event_data.get("network_matched_filter_snr_lower"),
        "network_matched_filter_snr_upper": event_data.get("network_matched_filter_snr_upper"),
        "far": event_data.get("far"),
        "p_astro": event_data.get("p_astro"),
        "luminosity_distance": event_data.get("luminosity_distance"),
        "luminosity_distance_lower": event_data.get("luminosity_distance_lower"),
        "luminosity_distance_upper": event_data.get("luminosity_distance_upper"),
        "redshift": event_data.get("redshift"),
        "redshift_lower": event_data.get("redshift_lower"),
        "redshift_upper": event_data.get("redshift_upper"),
        "mass_1_source": event_data.get("mass_1_source"),
        "mass_1_source_lower": event_data.get("mass_1_source_lower"),
        "mass_1_source_upper": event_data.get("mass_1_source_upper"),
        "mass_2_source": event_data.get("mass_2_source"),
        "mass_2_source_lower": event_data.get("mass_2_source_lower"),
        "mass_2_source_upper": event_data.get("mass_2_source_upper"),
        "chirp_mass_source": event_data.get("chirp_mass_source"),
        "chirp_mass_source_lower": event_data.get("chirp_mass_source_lower"),
        "chirp_mass_source_upper": event_data.get("chirp_mass_source_upper"),
        "total_mass_source": event_data.get("total_mass_source"),
        "total_mass_source_lower": event_data.get("total_mass_source_lower"),
        "total_mass_source_upper": event_data.get("total_mass_source_upper"),
        "final_mass_source": event_data.get("final_mass_source"),
        "final_mass_source_lower": event_data.get("final_mass_source_lower"),
        "final_mass_source_upper": event_data.get("final_mass_source_upper"),
        "chi_eff": event_data.get("chi_eff"),
        "chi_eff_lower": event_data.get("chi_eff_lower"),
        "chi_eff_upper": event_data.get("chi_eff_upper"),
        "jsonurl": event_data.get("jsonurl"),
    }

def main():
    print_status("[STEP 00] Querying GWTC combined catalogs from GWOSC...", "PROCESS")

    combined_events = {}
    catalog_stats = {}

    for catalog_name, url in CATALOGS:
        print_status(f"  [INFO] Fetching {catalog_name}...", "INFO")
        raw_events = fetch_catalog_events(catalog_name, url)
        total = len(raw_events)

        with_dl = sum(1 for e in raw_events.values() if e.get("luminosity_distance") is not None)
        with_z = sum(1 for e in raw_events.values() if e.get("redshift") is not None)
        with_snr = sum(1 for e in raw_events.values() if e.get("network_matched_filter_snr") is not None)

        catalog_stats[catalog_name] = {
            "total_events": total,
            "events_with_dl": with_dl,
            "events_with_redshift": with_z,
            "events_with_snr": with_snr,
        }

        print_status(
            f"  [INFO] {catalog_name}: {total} events, {with_dl} with d_L, {with_z} with z, {with_snr} with SNR",
            "INFO",
        )

        # Merge into combined dict, with later catalogs overwriting earlier ones
        for event_name, event_data in raw_events.items():
            params = extract_event_params(event_data)
            params["event_name"] = event_name
            params["catalog_source"] = catalog_name
            # Use commonName as deduplication key if available, else event_name
            key = params.get("commonName") or event_name
            combined_events[key] = params

    total_unique = len(combined_events)
    event_list = list(combined_events.values())
    event_list.sort(key=lambda e: e.get("GPS") or 0)

    # Check data completeness of combined catalog
    events_with_dl = sum(1 for e in event_list if e.get("luminosity_distance") is not None)
    events_with_z = sum(1 for e in event_list if e.get("redshift") is not None)
    events_with_snr = sum(1 for e in event_list if e.get("network_matched_filter_snr") is not None)

    # Save raw combined catalog
    catalog_file = DATA_DIR / "gwtc_combined_catalog.json"
    with open(catalog_file, "w") as f:
        json.dump({
            "query_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "catalogs_downloaded": [name for name, _ in CATALOGS],
            "catalog_stats": catalog_stats,
            "total_unique_events": total_unique,
            "events_with_luminosity_distance": events_with_dl,
            "events_with_redshift": events_with_z,
            "events_with_snr": events_with_snr,
            "events": event_list,
        }, f, indent=2)

    print_status(f"  [INFO] Combined unique events: {total_unique}", "INFO")
    print_status(f"  [INFO] Events with d_L: {events_with_dl}", "INFO")
    print_status(f"  [INFO] Events with redshift: {events_with_z}", "INFO")
    print_status(f"  [INFO] Events with SNR: {events_with_snr}", "INFO")

    # Data availability status
    if events_with_dl == 0:
        status_note = (
            "Combined GWTC catalogs available ({n} unique events) but detailed "
            "posterior parameters (d_L, redshift) not yet published in the "
            "public API. Pipeline uses available SNR/FAR metadata."
        ).format(n=total_unique)
        status = "PARTIAL"
    else:
        status_note = (
            f"Combined GWTC data available with {events_with_dl} unique events "
            f"having d_L measurements across {len(CATALOGS)} catalogs."
        )
        status = "COMPLETE"

    result = {
        "step": "00",
        "title": "Download Combined GWTC Catalogs",
        "status": status,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": status_note,
        "data_sources": {
            "gwosc": "https://gwosc.org/",
            "gwtc1_api": "https://gwosc.org/eventapi/json/GWTC-1-confident/",
            "gwtc2_api": "https://gwosc.org/eventapi/json/GWTC-2/",
            "gwtc3_api": "https://gwosc.org/eventapi/json/GWTC-3-confident/",
            "gwtc5_api": "https://gwosc.org/eventapi/json/GWTC-5.0/",
        },
        "catalog_stats": catalog_stats,
        "combined_stats": {
            "total_unique_events": total_unique,
            "events_with_dl": events_with_dl,
            "events_with_redshift": events_with_z,
            "events_with_snr": events_with_snr,
        },
        "files_downloaded": [{
            "file": str(catalog_file.relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(catalog_file),
            "size_bytes": catalog_file.stat().st_size,
        }],
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 00] {status}", "PROCESS")
    print_status(f"           Output written to {OUTPUT}", "INFO")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_00_download_gwtc5_catalog", log_dir / "step_00_download_gwtc5_catalog.log")
    set_step_logger(logger)
    main()