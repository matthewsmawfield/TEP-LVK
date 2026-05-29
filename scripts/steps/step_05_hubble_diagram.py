#!/usr/bin/env python3
"""
TEP-LVK Step 05 — Hubble Diagram

Construct the Hubble diagram data from available GW events.
Builds the d_L vs. z arrays for GR and TEP-adjusted distances.
"""

import json
import time
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status


import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_05_hubble_diagram.json"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def main():
    print_status("[STEP 05] Constructing Hubble diagram data...", "PROCESS")

    tep_data = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")
    if not tep_data:
        print_status("  [FAIL] Step 04 output not found. Run step 04 first.", "ERROR")
        return

    events = tep_data.get("events", [])

    # Build data arrays for plotting
    gr_data = []
    tep_data_points = []
    for evt in events:
        z = evt.get("redshift")
        dl_gr = evt.get("d_L_GR_Mpc")
        dl_tep = evt.get("d_L_TEP_Mpc")
        if z is not None and dl_gr is not None:
            gr_data.append({"z": z, "d_L_Mpc": dl_gr})
        if z is not None and dl_tep is not None:
            tep_data_points.append({"z": z, "d_L_Mpc": dl_tep})

    H0_CMB = 67.4
    H0_SH0ES = 73.0

    print_status(f"  [INFO] Events with GR d_L+z: {len(gr_data)}", "INFO")
    print_status(f"  [INFO] Events with TEP d_L+z: {len(tep_data_points)}", "INFO")

    result = {
        "step": "05",
        "title": "Hubble Diagram",
        "status": "COMPLETE" if len(gr_data) > 0 else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "curves": {
            "lcdm": {
                "description": "Standard ΛCDM luminosity distance curve",
                "h0": H0_CMB,
                "omega_m": 0.315,
                "omega_lambda": 0.685,
            },
            "raw_gw": {
                "description": "Unadjusted combined GWTC standard siren distances",
                "data_points": gr_data,
                "count": len(gr_data),
            },
            "tep_adjusted": {
                "description": "TEP-adjusted GW distances with conformal scaling",
                "data_points": tep_data_points,
                "count": len(tep_data_points),
            },
        },
        "tension_baselines": {
            "planck_h0": {"value": H0_CMB, "source": "Planck 2018/2025 CMB"},
            "sh0es_h0": {"value": H0_SH0ES, "source": "Riess et al. SH0ES"},
            "tension_sigma": 5.0,
        },
        "output_figure": str(FIGURES_DIR / "fig_01_hubble_diagram.png"),
        "note": (
            f"Hubble diagram data built with {len(gr_data)} GR points and "
            f"{len(tep_data_points)} TEP-adjusted points from combined GWTC catalogs."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 05] Complete. Output written to {OUTPUT}", "SUCCESS")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_05_hubble_diagram", log_dir / "step_05_hubble_diagram.log")
    set_step_logger(logger)
    main()