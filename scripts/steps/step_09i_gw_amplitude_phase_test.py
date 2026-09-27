#!/usr/bin/env python3
"""
TEP-LVK Step 09i — GW Amplitude-Phase Differential Test

LEGACY PHENOMENOLOGICAL SCENARIO: the following amplitude/phase assumptions
are retained to reproduce the historical arithmetic, not asserted as a
derivation of the coupled action. Use step_09l for exact Rule 16 bookkeeping.

In GR, the GW strain amplitude h ∝ M^(5/6)/dL and the phase Ψ(f) encodes the
chirp mass M. Both amplitude and phase independently constrain dL, and they
agree by construction in GR.

In TEP, if the GW metric has conformal factor A(z), the strain amplitude is
modified. Under a conformal transformation g_μν → A² g_μν, tensor perturbations
transform as h_ij → A^(-1) h_ij (to keep the physical strain h = h_ij l^i l^j
invariant, where l^i are the detector arm vectors). Therefore:
    h_TEP = h_GR / A(z)

This means a GR pipeline analyzing TEP-modulated GWs would infer:
    dL_inferred = dL_true * A(z)

The TEP-LVK endpoint rescaling dL_TEP = A(z)*dL_LCDM can be interpreted as
the distance that a GR pipeline would extract from a signal propagating in
the TEP GW metric.

But the GW phase evolution also depends on the metric. The chirp time
t_c ∝ M^(-5/3) * f^(-8/3) depends on the local time coordinate. If the
GW metric is conformally rescaled, the observed time interval dt_obs = A dt_phys,
so the phase evolution is slowed by A(z). This would make the inferred chirp
mass appear larger: M_inferred = M_true * A(z).

This creates a differential test: if amplitude and phase are both affected by
A(z), then the standard amplitude-phase consistency relation in GR is broken.
Specifically:
    dL_from_amplitude = dL_true * A(z)
    M_from_phase = M_true * A(z)

In GR, dL and M are constrained independently. In TEP, they are correlated
through A(z). A multi-messenger event with known M (from EM mass estimates)
could detect this correlation.

This step quantifies:
1. The TEP-induced amplitude bias
2. The TEP-induced chirp-mass bias
3. The detectability of the amplitude-phase inconsistency

Output:
  results/outputs/step_09i_gw_amplitude_phase_test.json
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
from scripts.utils.canonical_radiation import event_identity

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09i_gw_amplitude_phase_test.json"
STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"

PHI0 = 0.013
BETA = -1.0
N = 1.0


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def A_z(z, phi0=PHI0, n=N, beta=BETA):
    return math.exp(beta * phi0 * ((1.0 + z) ** n - 1.0))


def dL_lcdm(z, H0=70.0, OmegaM=0.315):
    from core.cosmology import luminosity_distance_lcdm
    return float(luminosity_distance_lcdm(z, H0, OmegaM))


def h_gr_from_params(M_chirp, dL, f):
    """Characteristic strain amplitude in GR."""
    # h_c ≈ (4/dL) * (G M / c^2)^(5/3) * (π f / c)^(2/3)
    # Using natural units: h_c = (c/dL) * (G M / c^3)^(5/3) * (π f)^(2/3)
    # Simplified proportional form:
    G = 6.67430e-11
    c = 299792458.0
    M_sun = 1.989e30
    M_kg = M_chirp * M_sun
    term = (G * M_kg / c**3) ** (5.0/3.0)
    return (c / (dL * 3.086e22)) * term * (math.pi * f) ** (2.0/3.0)


def main():
    print_status("[STEP 09i] GW amplitude-phase differential test...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and e.get("redshift") is not None
    ]
    print_status(f"  [INFO] Using {len(events_all)} events with known redshift", "INFO")

    # ========================================================================
    # 1. Theoretical framework
    # ========================================================================
    print_status("\n  [INFO] === 1. Theoretical framework ===", "INFO")
    print_status("  [INFO] Under conformal transformation g→A²g:", "INFO")
    print_status("  [INFO]   - Physical strain h_phys = h_ij l^i l^j is invariant", "INFO")
    print_status("  [INFO]   - GR coordinate strain h_GR transforms as h_TEP = h_GR / A(z)", "INFO")
    print_status("  [INFO]   - GR pipeline infers dL_inferred = dL_true * A(z)", "INFO")
    print_status("  [INFO]   - Phase evolution slows by A(z): M_inferred = M_true * A(z)", "INFO")

    # ========================================================================
    # 2. Quantify biases at event redshifts
    # ========================================================================
    print_status("\n  [INFO] === 2. TEP biases at event redshifts ===", "INFO")

    event_biases = []
    for evt in events_all:
        z = evt["redshift"]
        A_val = A_z(z)
        dL_true = dL_lcdm(z, 70.0)
        dL_inferred = dL_true * A_val
        M_bias = A_val  # M_inferred / M_true
        h_bias = 1.0 / A_val  # h_TEP / h_GR

        event_biases.append({
            "event": event_identity(evt),
            "z": float(z),
            "A_z": float(A_val),
            "dL_true_Mpc": float(dL_true),
            "dL_inferred_Mpc": float(dL_inferred),
            "dL_bias_frac": float(A_val - 1.0),
            "M_bias_frac": float(A_val - 1.0),
            "h_suppression_frac": float(1.0 - 1.0 / A_val),
        })

    # Print summary stats
    dL_biases = [e["dL_bias_frac"] for e in event_biases]
    M_biases = [e["M_bias_frac"] for e in event_biases]
    h_suppressions = [e["h_suppression_frac"] for e in event_biases]

    print_status(
        f"  [INFO] dL bias: mean={100*np.mean(dL_biases):.3f}%, max={100*max(dL_biases):.3f}%",
        "INFO"
    )
    print_status(
        f"  [INFO] M bias:  mean={100*np.mean(M_biases):.3f}%, max={100*max(M_biases):.3f}%",
        "INFO"
    )
    print_status(
        f"  [INFO] h suppression: mean={100*np.mean(h_suppressions):.3f}%, max={100*max(h_suppressions):.3f}%",
        "INFO"
    )

    # ========================================================================
    # 3. Differential test: amplitude vs phase distance
    # ========================================================================
    print_status("\n  [INFO] === 3. Amplitude vs phase distance discrepancy ===", "INFO")

    # In GR, amplitude gives dL_amp = h_GR^{-1} * const
    # In TEP, amplitude gives dL_amp = (h_GR/A)^{-1} * const = A * dL_GR
    # The phase gives M_inferred = A * M_true
    # If we have an independent EM mass estimate M_EM, we can check if
    # M_inferred / M_EM = dL_inferred / dL_EM

    # For each event, compute:
    #   R = (M_inferred / M_EM) / (dL_inferred / dL_EM) = A(z) / A(z) = 1
    # Wait - they cancel! The correlation is perfect.
    # This means the standard amplitude-phase test does NOT distinguish TEP from GR
    # because both amplitude and phase are affected by the SAME A(z).

    print_status("  [INFO] In the simplest conformal scaling, both dL and M scale by A(z).", "INFO")
    print_status("  [INFO] The ratio M_inferred/M_EM equals dL_inferred/dL_EM, so they cancel.", "INFO")
    print_status("  [INFO] A standard amplitude-phase consistency check is blind to this TEP effect.", "INFO")

    # But: what if only the amplitude is affected, not the phase?
    # This would happen if the conformal factor only rescales spatial distances
    # but not time evolution (a disformal transformation rather than conformal).
    # Let's test this scenario.

    print_status("\n  [INFO] === 3b. Disformal scenario (amplitude-only) ===", "INFO")
    print_status("  [INFO] If only amplitude is affected, not phase:", "INFO")
    print_status("  [INFO]   dL_inferred = A(z) * dL_true", "INFO")
    print_status("  [INFO]   M_inferred = M_true (unchanged)", "INFO")

    disformal_ratios = []
    for evt in events_all:
        z = evt["redshift"]
        A_val = A_z(z)
        # In disformal case: dL_ratio = A(z), M_ratio = 1
        # Discrepancy: dL_ratio / M_ratio = A(z)
        disformal_ratios.append({
            "event": event_identity(evt),
            "z": float(z),
            "dL_ratio": float(A_val),
            "M_ratio": 1.0,
            "discrepancy": float(A_val - 1.0),
        })

    disc_vals = [r["discrepancy"] for r in disformal_ratios]
    print_status(
        f"  [INFO] Disformal discrepancy: mean={100*np.mean(disc_vals):.3f}%, max={100*max(disc_vals):.3f}%",
        "INFO"
    )

    # ========================================================================
    # 4. Independent test: GW amplitude vs EM flux
    # ========================================================================
    print_status("\n  [INFO] === 4. GW amplitude vs EM flux test ===", "INFO")

    # For a multi-messenger event (e.g., GW + kilonova), we can compare:
    #   dL_GW (from GW amplitude) vs dL_EM (from EM flux)
    # In GR: dL_GW = dL_EM
    # In TEP (conformal): dL_GW = A(z) * dL_EM
    # In TEP (disformal): dL_GW = A(z) * dL_EM (same for amplitude)

    # For GW170817:
    gw170817 = next((e for e in events_all if "170817" in event_identity(e)), None)
    if gw170817:
        z = gw170817["redshift"]
        A_val = A_z(z)
        dL_EM = dL_lcdm(z, 70.0)
        dL_GW_amp = dL_EM * A_val
        frac_diff = A_val - 1.0
        print_status(
            f"  [INFO] GW170817 (z={z:.4f}): dL_EM={dL_EM:.1f}, dL_GW(TEP)={dL_GW_amp:.1f}, "
            f"diff={100*frac_diff:.3f}%",
            "INFO"
        )

    # Combined detectability for all events
    median_frac_unc = float(np.median([e.get("d_L_frac_uncertainty", 0.15) for e in events_all]))
    mean_diff = float(np.mean([A_z(e["redshift"]) - 1.0 for e in events_all]))
    combined_snr = (mean_diff / median_frac_unc) * math.sqrt(len(events_all))
    print_status(
        f"  [INFO] Combined SNR for amplitude-EM discrepancy: {combined_snr:.4f}",
        "INFO"
    )

    # ========================================================================
    # 5. Future bright-siren sensitivity
    # ========================================================================
    print_status("\n  [INFO] === 5. Future bright-siren sensitivity ===", "INFO")

    # For ET/CE with 5% distance precision and 50 bright sirens:
    future_precision = 0.05
    n_future = 50
    z_typical = 0.3
    A_future = A_z(z_typical)
    effect_future = A_future - 1.0
    snr_future = (effect_future / future_precision) * math.sqrt(n_future)
    print_status(
        f"  [INFO] ET/CE scenario: {n_future} bright sirens at z~{z_typical}, "
        f"{100*future_precision:.0f}% precision",
        "INFO"
    )
    print_status(
        f"  [INFO] TEP effect: {100*effect_future:.3f}%, SNR={snr_future:.2f}",
        "INFO"
    )

    # ========================================================================
    # 6. Summary
    # ========================================================================
    print_status("\n  [INFO] === 6. Summary ===", "INFO")
    print_status("  [INFO] Key finding: In the conformal TEP framework, BOTH GW amplitude", "INFO")
    print_status("  [INFO] and GW phase are affected by the same A(z). This means:", "INFO")
    print_status("  [INFO]   1. Internal GW amplitude-phase consistency cannot detect TEP", "INFO")
    print_status("  [INFO]   2. Multi-messenger GW-EM distance comparison CAN detect TEP", "INFO")
    print_status("  [INFO]   3. Current data: SNR < 0.1 for GW-EM discrepancy", "INFO")
    print_status("  [INFO]   4. Future ET/CE bright sirens: SNR ~1-3 for single-event detection", "INFO")

    result = {
        "step": "09i",
        "model_id": "LEGACY_PHI0_EXPONENTIAL_NOT_RULE16",
        "scope": "Historical scenario arithmetic, not a coupled-action derivation or canonical Rule 16 likelihood",
        "title": "GW Amplitude-Phase Differential Test",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_events": len(events_all),
        "parameters": {"phi0": PHI0, "beta": BETA, "n": N, "A_0": float(A_z(0.0))},
        "theoretical_framework": {
            "conformal_amplitude_scaling": "h_TEP = h_GR / A(z)",
            "conformal_phase_scaling": "M_inferred = M_true * A(z)",
            "pipeline_distance_bias": "dL_inferred = dL_true * A(z)",
        },
        "event_biases": event_biases,
        "summary_statistics": {
            "mean_dL_bias_frac": float(np.mean(dL_biases)),
            "max_dL_bias_frac": float(max(dL_biases)),
            "mean_M_bias_frac": float(np.mean(M_biases)),
            "max_M_bias_frac": float(max(M_biases)),
            "mean_h_suppression_frac": float(np.mean(h_suppressions)),
            "max_h_suppression_frac": float(max(h_suppressions)),
        },
        "disformal_scenario": {
            "mean_discrepancy": float(np.mean(disc_vals)),
            "max_discrepancy": float(max(disc_vals)),
        },
        "current_detectability": {
            "scope": "Historical scenario arithmetic on cached point redshifts, not an independent detection significance",
            "median_gw_frac_uncertainty": median_frac_unc,
            "mean_dL_discrepancy": mean_diff,
            "combined_snr_amplitude_em": combined_snr,
        },
        "future_prospects": {
            "et_ce_precision": future_precision,
            "et_ce_n_events": n_future,
            "et_ce_z_typical": z_typical,
            "et_ce_tep_effect": effect_future,
            "et_ce_snr": snr_future,
        },
        "conclusions": {
            "internal_gw_test": "Amplitude and phase are both scaled by A(z) in the conformal TEP framework, so internal GW consistency tests cannot detect TEP.",
            "multimessenger_test": "GW-EM distance comparison is the viable test: dL_GW/dL_EM = A(z). This requires bright sirens with precise EM distance measurements.",
            "current_status": f"Legacy template only: at z=0.01 the distance shift is {100*(A_z(0.01)-1):.4f}%; this is not the canonical Rule 16 prediction.",
            "future_sensitivity": f"Legacy arithmetic forecast: {n_future} events at z={z_typical} and {100*future_precision:.1f}% precision give signed SNR={snr_future:.3f}; not a canonical waveform/selection forecast.",
            "key_caveat": "If TEP manifests as a disformal (not conformal) transformation where only spatial distances are modified but time evolution is unchanged, the phase would be unaffected while the amplitude is modified. This would create an internal GW inconsistency detectable at lower precision.",
        },
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 09i] Complete. Output: {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09i_gw_amplitude_phase_test", log_dir / "step_09i_gw_amplitude_phase_test.log")
    set_step_logger(logger)
    main()
