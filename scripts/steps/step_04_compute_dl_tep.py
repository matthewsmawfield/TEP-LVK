#!/usr/bin/env python3
"""
TEP-LVK Step 04 — Compute d_L (TEP)

Compute the locked TEP conformal scaling factor A(z) and the
matter-frame distance implied by a GW-inferred GR luminosity distance:

    d_L^GW(model) = A(z) * d_L^matter
    d_L^matter(corrected) = d_L^GR(observed) / A(z)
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

from core import constants as tep_const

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
        A(z) = exp(beta * phi(z))

    For small |φ| this gives A(z) ≈ 1 + beta_A*phi_0*(1+z)^n,
    which increases with redshift — the TEP signature is a
    redshift-dependent distance bias, not a uniform rescaling.
    """
    return phi_0 * np.power(1.0 + z, n)


def phenomenological_redshift_factor(z, beta=tep_const.BETA_A, phi_0=-0.013, n=1.0):
    """Compute redshift-dependent conformal factor A(z)."""
    phi_z = phi_cosmological(z, phi_0, n)
    return math.exp(beta * phi_z)


def main():
    print_status("[STEP 04] Computing TEP luminosity distances...", "PROCESS")

    gr_data = load_json_safe(STEP03_OUTPUT)
    if not gr_data:
        print_status("  [FAIL] Step 03 output not found. Run step 03 first.", "ERROR")
        sys.exit(1)

    # TEP cosmological parameters — lab-calibrated values
    # These are FIXED inputs to this step, not fitted from GW data.
    # The independent GW constraint on the conformal coupling amplitude
    # is performed in step_06, where beta is left free in the MCMC.
    PHI_0 = -0.013          # Lab-calibrated present-day scalar field
    PHI_0_ERR = 0.003       # Lab calibration uncertainty (from NIST inter-site)
    N_INDEX = 1.0           # Matter-density scaling exponent (lab convention)
    N_INDEX_ERR = 0.3       # Prior uncertainty on redshift scaling
    BETA = tep_const.BETA_A  # Lab-scale conformal coupling convention (locked here)

    # Representative A at z=0 for reference
    A_Z0 = phenomenological_redshift_factor(0.0, BETA, PHI_0, N_INDEX)

    events = gr_data.get("events", [])
    tep_events = []
    scaled_count = 0

    for evt in events:
        dl_gr = evt.get("d_L_Mpc")
        z = evt.get("redshift")

        if dl_gr is not None and z is not None and z >= 0:
            a_z = phenomenological_redshift_factor(z, BETA, PHI_0, N_INDEX)
            dl_tep = dl_gr / a_z
            scaled_count += 1
        else:
            dl_tep = None
            a_z = None

        tep_events.append({
            "event_name": evt.get("event_name"),
            "commonName": evt.get("commonName"),
            "redshift": z,
            "redshift_posterior": evt.get("redshift_posterior"),
            "d_L_GR_Mpc": dl_gr,
            "d_L_TEP_Mpc": dl_tep,
            "d_L_frac_uncertainty": evt.get("d_L_frac_uncertainty"),
            "scaling_factor_A": a_z,
            "quality": evt.get("quality"),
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
        "transformation": "d_L^matter(corrected) = d_L^GR(observed) / A(z); model prediction is d_L^GW = A(z) * d_L^ΛCDM",
        "cosmological_model": {
            "phi_0": PHI_0,
            "phi_0_err": PHI_0_ERR,
            "n": N_INDEX,
            "n_err": N_INDEX_ERR,
            "beta_A": BETA,
            "phi_z_model": "phi(z) = phi_0 * (1+z)^n",
            "A_z_model": "A(z) = exp(beta * phi(z))",
            "parameter_status": "FIXED_LAB_CALIBRATED",
            "note": (
                "These parameters are FIXED lab-calibrated inputs, not fitted from GW data. "
                "The independent GW constraint on the conformal coupling amplitude is performed "
                "in step_06, where beta is left FREE with a flat prior. This step computes the "
                "forward model; it does not independently constrain the parameters."
            ),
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
            f"Computed redshift-dependent TEP scaling A(z) and matter-frame corrected "
            f"distances for {scaled_count} events. The likelihood compares observed "
            "GW distances to the forward model d_L^GW = A(z) d_L^ΛCDM."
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