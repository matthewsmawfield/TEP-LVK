#!/usr/bin/env python3
"""
TEP-LVK Step 04 — Compute d_L (TEP)

Historical phenomenological calculation; not the exact Rule 16 model.
The canonical interface is in scripts.utils.canonical_radiation.
Compute the legacy scaling factor A(z) and the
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

def phi_cosmological(z, phi_0=0.013, n=1.0):
    """
    Cosmological scalar field profile φ(z).

    In the TEP framework, the background scalar field tracks the matter
    density evolution in this historical phenomenological template:

        φ(z) = φ_0 * ((1 + z)^n - 1)

    where φ_0 > 0 is the deviation amplitude (~ 0.013, from the retired
    lab-scale benchmark; see issue 22-3) and n captures the density
    scaling. The (1+z)^n - 1 deviation form enforces φ(0) = 0 and
    A(0) = 1 (the ambient present-day convention), while φ_0 > 0 gives
    φ(z) > 0 in the past — required by the corpus sign convention
    (A_em < A_0 under 1+z = A_0/A_em with beta_A = -1).

    The conformal factor is then:
        A(z) = exp(beta * phi(z))

    For small |φ| this gives A(z) ≈ 1 + beta_A*phi_0*((1+z)^n - 1),
    which decreases with redshift — the TEP signature is a
    redshift-dependent distance bias, not a uniform rescaling.
    """
    return phi_0 * (np.power(1.0 + z, n) - 1.0)


def phenomenological_redshift_factor(z, beta=tep_const.BETA_A, phi_0=0.013, n=1.0):
    """Compute redshift-dependent conformal factor A(z)."""
    phi_z = phi_cosmological(z, phi_0, n)
    return math.exp(beta * phi_z)


def main():
    print_status("[STEP 04] Computing TEP luminosity distances...", "PROCESS")

    gr_data = load_json_safe(STEP03_OUTPUT)
    if not gr_data:
        print_status("  [FAIL] Step 03 output not found. Run step 03 first.", "ERROR")
        sys.exit(1)

    # Historical benchmark parameters, retained to reproduce the legacy branch.
    # These are FIXED inputs to this step, not fitted from GW data.
    # The independent GW constraint on the conformal coupling amplitude
    # is performed in step_06, where beta is left free in the MCMC.
    PHI_0 = 0.013          # Historical phenomenological deviation amplitude
    PHI_0_ERR = 0.003       # Historical benchmark uncertainty
    N_INDEX = 1.0           # Historical template exponent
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
            "redshift_err": evt.get("redshift_err"),
            "redshift_source": evt.get("redshift_source"),
            "redshift_posterior": evt.get("redshift_posterior"),
            "d_L_GR_Mpc": dl_gr,
            "d_L_TEP_Mpc": dl_tep,
            "d_L_frac_uncertainty": evt.get("d_L_frac_uncertainty"),
            "d_L_frac_lower": evt.get("d_L_frac_lower"),
            "d_L_frac_upper": evt.get("d_L_frac_upper"),
            "redshift_posterior_sky": evt.get("redshift_posterior_sky"),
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
        "model_id": "LEGACY_PHI0_EXPONENTIAL_NOT_RULE16",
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
            "phi_z_model": "phi(z) = phi_0 * ((1+z)^n - 1)",
            "A_z_model": "A(z) = exp(beta * phi(z))",
            "parameter_status": "HISTORICAL_BENCHMARK_NOT_CANONICAL_RULE16",
            "note": (
                "These fixed historical inputs reproduce the legacy exponential template. "
                "They are not the exact Rule 16 distance/mass map. The free-beta legacy "
                "likelihood does not measure the universal canonical bare coupling. "
                "Use step_09l for the canonical interface and redshift provenance audit."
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
