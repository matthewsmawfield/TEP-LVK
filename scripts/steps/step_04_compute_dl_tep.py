#!/usr/bin/env python3
"""
TEP-LVK Step 04 — Compute d_L (TEP)

Apply the TEP conformal scaling factor A(φ) to the GR
luminosity distances to compute the effective distance:

    d_L^(TEP) = A(φ) * d_L^(GR)
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "tep_core"))

import constants as tep_const
import conformal_scaling as tep_cs

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"

STEP03_OUTPUT = RESULTS_DIR / "step_03_compute_dl_gr.json"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def phi_cosmological(z, phi_0=-0.013, n=1.0):
    """
    Cosmological scalar field profile φ(z).

    In the TEP framework, the background scalar field tracks the matter
    density evolution. A simple model is:

        φ(z) = φ_0 * (1 + z)^n

    where φ_0 is the present-day value (calibrated from lab-scale
    measurements, ~ -0.013) and n captures the density scaling.
    For matter domination n ≈ 3/2 (since φ ∝ ρ_m^γ with γ ≈ 1/2).

    The conformal factor is then:
        A(z) = exp(2 * β_conf * φ(z))

    For small |φ| this gives A(z) ≈ 1 + 2*β_conf*φ_0*(1+z)^n,
    which increases with redshift — the TEP signature is a
    redshift-dependent distance bias, not a uniform rescaling.
    """
    return phi_0 * np.power(1.0 + z, n)


def conformal_factor_z(z, beta=tep_const.BETA_CONF, phi_0=-0.013, n=1.0):
    """Compute redshift-dependent conformal factor A(z)."""
    phi_z = phi_cosmological(z, phi_0, n)
    return math.exp(2.0 * beta * phi_z)


def main():
    print_status("[STEP 04] Computing TEP luminosity distances...", "PROCESS")

    gr_data = load_json_safe(STEP03_OUTPUT)
    if not gr_data:
        print_status("  [FAIL] Step 03 output not found. Run step 03 first.", "ERROR")
        sys.exit(1)

    # TEP cosmological parameters
    PHI_0 = -0.013          # Present-day scalar field (from lab-scale calibration)
    N_INDEX = 1.0           # Matter-density scaling exponent
    BETA = tep_const.BETA_CONF

    # Representative A at z=0 for reference
    A_Z0 = conformal_factor_z(0.0, BETA, PHI_0, N_INDEX)

    events = gr_data.get("events", [])
    tep_events = []
    scaled_count = 0

    for evt in events:
        dl_gr = evt.get("d_L_Mpc")
        z = evt.get("redshift")

        if dl_gr is not None and z is not None and z >= 0:
            a_z = conformal_factor_z(z, BETA, PHI_0, N_INDEX)
            dl_tep = a_z * dl_gr
            scaled_count += 1
        else:
            dl_tep = None
            a_z = None

        tep_events.append({
            "event_name": evt.get("event_name"),
            "commonName": evt.get("commonName"),
            "redshift": z,
            "d_L_GR_Mpc": dl_gr,
            "d_L_TEP_Mpc": dl_tep,
            "scaling_factor_A": a_z,
        })

    # Compute mean scaling across the sample
    a_values = [e["scaling_factor_A"] for e in tep_events if e["scaling_factor_A"] is not None]
    a_mean = float(np.mean(a_values)) if a_values else None
    a_min = float(np.min(a_values)) if a_values else None
    a_max = float(np.max(a_values)) if a_values else None

    print_status(f"  [INFO] Total events: {len(events)}", "INFO")
    print_status(f"  [INFO] Events with TEP scaling applied: {scaled_count}", "INFO")
    print_status(f"  [INFO] A(z=0) = {A_Z0:.6f}", "INFO")
    if a_mean:
        print_status(f"  [INFO] A(z) mean = {a_mean:.6f}, range [{a_min:.6f}, {a_max:.6f}]", "INFO")
    print_status(f"  [INFO] φ_0 = {PHI_0}, n = {N_INDEX}", "INFO")
    print_status(f"  [INFO] TEP prediction: distance bias grows with redshift", "INFO")

    result = {
        "step": "04",
        "title": "Compute d_L (TEP)",
        "status": "COMPLETE" if scaled_count > 0 else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "transformation": "d_L^(TEP) = A(z) * d_L^(GR)",
        "cosmological_model": {
            "phi_0": PHI_0,
            "n": N_INDEX,
            "beta_conf": BETA,
            "phi_z_model": "phi(z) = phi_0 * (1+z)^n",
            "A_z_model": "A(z) = exp(2 * beta * phi(z))",
            "note": "Redshift-dependent scaling: A increases with z, producing a non-degenerate modification to the distance-redshift relation.",
        },
        "scaling_stats": {
            "A_at_z0": A_Z0,
            "A_mean": a_mean,
            "A_min": a_min,
            "A_max": a_max,
        },
        "events": tep_events,
        "stats": {
            "total_events": len(events),
            "scaled_events": scaled_count,
        },
        "note": (
            f"Applied redshift-dependent TEP scaling A(z) to {scaled_count} events. "
            "The scaling grows with redshift, producing a non-uniform modification "
            "to the distance-redshift relation that is testable against ΛCDM."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 04] Complete. Output written to {OUTPUT}", "SUCCESS")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_04_compute_dl_tep", log_dir / "step_04_compute_dl_tep.log")
    set_step_logger(logger)
    main()