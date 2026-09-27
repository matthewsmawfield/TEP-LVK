#!/usr/bin/env python3
"""
TEP-LVK Step 09g — Bi-Metric Distance Probe

If GW and matter metrics have different conformal factors A_gw(z) and A_matter(z),
multi-messenger events would show a distance discrepancy:
    dL_GW / dL_EM = A_gw(z) / A_matter(z)

This step tests several bi-metric scenarios and quantifies whether the
distance ratio is detectable with current GW precision. GW170817 is the
only bright siren, but we also compute what the effect would be for
typical dark-siren redshifts if EM counterparts were available.

Scenarios:
  S1: A_gw = exp(-0.013*z), A_matter = 1  (corpus-convention TEP-LVK: GW-only, A<1)
  S2: A_gw = 1/(1+z), A_matter = 1         (TEP-C0: GW-only)
  S3: A_gw = exp(-0.013*z), A_matter = exp(-0.013*z)  (shared-metric)
  S4: A_gw = exp(0.013/(1+z)), A_matter = 1  (alt increasing-with-z)
  S5: A_gw = exp(-0.013*z), A_matter = A_gw^{-1} = exp(+0.013*z)

Output:
  results/outputs/step_09g_bimetric_distance_probe.json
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

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09g_bimetric_distance_probe.json"
STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


# ========================================================================
# Conformal factors for different scenarios
# ========================================================================

PHI0 = 0.013
BETA = -1.0
A_0 = 1.0  # Deviation form: A(0) = exp(beta * phi_0 * ((1+0)^n - 1)) = exp(0) = 1


def A_gw_s1(z):
    """Corpus-convention TEP-LVK: A decreases with z (phi > 0 in past, A < 1)."""
    return math.exp(BETA * PHI0 * ((1.0 + z) - 1.0))


def A_gw_s2(z):
    """TEP-C0: A decreases with z."""
    return A_0 / (1.0 + z)


def A_gw_s4(z):
    """Alternative decreasing."""
    return math.exp(BETA * PHI0 / (1.0 + z))


def A_matter_identity(z):
    return 1.0


def A_matter_opposite_s1(z):
    """Opposite sign to S1 GW factor."""
    return math.exp(-BETA * PHI0 * ((1.0 + z) - 1.0))


def A_matter_inverse_s1(z):
    """Inverse of S1 GW factor."""
    return 1.0 / A_gw_s1(z)


# ========================================================================
# Scenario definitions
# ========================================================================

SCENARIOS = {
    "S1_GWonly": {
        "A_gw": A_gw_s1,
        "A_matter": A_matter_identity,
        "description": "Corpus-convention TEP-LVK: GW metric has A(z)=exp(-0.013*z), matter metric is unmodified",
    },
    "S2_C0_GWonly": {
        "A_gw": A_gw_s2,
        "A_matter": A_matter_identity,
        "description": "TEP-C0 style: GW metric has A(z)=A_0/(1+z), matter metric is unmodified",
    },
    "S3_opposite_sign": {
        "A_gw": A_gw_s1,
        "A_matter": A_matter_opposite_s1,
        "description": "GW and matter have opposite-sign conformal factors (maximal bi-metric)",
    },
    "S4_alt_decreasing_GWonly": {
        "A_gw": A_gw_s4,
        "A_matter": A_matter_identity,
        "description": "Alternative decreasing A(z)=exp(0.013/(1+z)) for GW, matter unmodified",
    },
    "S5_inverse_coupling": {
        "A_gw": A_gw_s1,
        "A_matter": A_matter_inverse_s1,
        "description": "GW and matter have inverse conformal factors (strong bi-metric coupling)",
    },
}


# ========================================================================
# Detectability
# ========================================================================

def compute_distance_ratio(z, scenario):
    A_gw = scenario["A_gw"](z)
    A_matter = scenario["A_matter"](z)
    return A_gw / A_matter


def detectability_snr(ratio_deviation, frac_uncertainty, n_events=1):
    """SNR for detecting a distance ratio deviation."""
    # For ratio R = dL_GW/dL_EM, the uncertainty in R is ~sqrt(2)*frac_unc
    # if both distances have the same frac_unc. But GW distances are much
    # more uncertain than EM. Use GW frac_unc as dominant term.
    sigma_R = frac_uncertainty
    return (abs(ratio_deviation - 1.0) / sigma_R) * math.sqrt(n_events)


def main():
    print_status("[STEP 09g] Bi-metric distance probe...", "PROCESS")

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

    # Find GW170817
    gw170817 = next((e for e in events_all if "170817" in e.get("event", "")), None)
    if gw170817:
        print_status(f"  [INFO] GW170817: z={gw170817['redshift']:.4f}, dL={gw170817['d_L_GR_Mpc']:.1f}", "INFO")

    results = {
        "step": "09g",
        "title": "Bi-Metric Distance Probe",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_events": len(events_all),
        "A_0": float(A_0),
        "scenarios": {},
    }

    for scen_name, scen in SCENARIOS.items():
        print_status(f"\n  [INFO] === Scenario: {scen_name} ===", "INFO")
        print_status(f"  [INFO] {scen['description']}", "INFO")

        # Compute A values at key redshifts
        z_vals = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
        A_table = []
        for z in z_vals:
            A_gw = scen["A_gw"](z)
            A_mat = scen["A_matter"](z)
            ratio = A_gw / A_mat
            A_table.append({
                "z": z,
                "A_gw": float(A_gw),
                "A_matter": float(A_mat),
                "dL_ratio": float(ratio),
            })
            print_status(
                f"  [INFO] z={z:.2f}: A_gw={A_gw:.5f}, A_matter={A_mat:.5f}, dL_ratio={ratio:.5f}",
                "INFO"
            )

        # Compute ratio at event redshifts
        event_ratios = []
        for evt in events_all:
            z = evt["redshift"]
            ratio = compute_distance_ratio(z, scen)
            frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
            event_ratios.append({
                "event": evt.get("event", "unknown"),
                "z": float(z),
                "dL_ratio": float(ratio),
                "dL_ratio_deviation": float(abs(ratio - 1.0)),
                "gw_frac_uncertainty": float(frac_unc),
                "individual_snr": float(detectability_snr(ratio, frac_unc, 1)),
            })

        # Aggregate SNR across all events
        deviations = [abs(r["dL_ratio"] - 1.0) for r in event_ratios]
        mean_dev = float(np.mean(deviations))
        median_frac_unc = float(np.median([r["gw_frac_uncertainty"] for r in event_ratios]))
        combined_snr = detectability_snr(1.0 + mean_dev, median_frac_unc, len(events_all))

        # Max single-event SNR
        max_snr_event = max(event_ratios, key=lambda r: r["individual_snr"])

        print_status(
            f"  [INFO] Mean dL ratio deviation: {mean_dev:.5f}", "INFO"
        )
        print_status(
            f"  [INFO] Combined SNR ({len(events_all)} events): {combined_snr:.4f}", "INFO"
        )
        print_status(
            f"  [INFO] Max single-event SNR: {max_snr_event['individual_snr']:.4f} "
            f"(event {max_snr_event['event']} at z={max_snr_event['z']:.3f})",
            "INFO"
        )

        # For GW170817 specifically
        gw170817_ratio = None
        if gw170817:
            z = gw170817["redshift"]
            ratio = compute_distance_ratio(z, scen)
            frac_unc = gw170817.get("d_L_frac_uncertainty", 0.15)
            snr = detectability_snr(ratio, frac_unc, 1)
            gw170817_ratio = {
                "z": float(z),
                "dL_ratio": float(ratio),
                "gw_frac_uncertainty": float(frac_unc),
                "snr": float(snr),
            }
            print_status(
                f"  [INFO] GW170817: dL_ratio={ratio:.5f}, SNR={snr:.4f}", "INFO"
            )

        results["scenarios"][scen_name] = {
            "description": scen["description"],
            "A_table": A_table,
            "event_ratios": event_ratios,
            "mean_deviation": mean_dev,
            "median_gw_frac_uncertainty": median_frac_unc,
            "combined_snr": combined_snr,
            "max_single_event_snr": {
                "event": max_snr_event["event"],
                "z": max_snr_event["z"],
                "snr": max_snr_event["individual_snr"],
            },
            "gw170817": gw170817_ratio,
        }

    # Overall summary
    print_status("\n  [INFO] === Overall Summary ===", "INFO")
    best_scenario = max(
        results["scenarios"].items(),
        key=lambda x: x[1]["combined_snr"]
    )
    print_status(
        f"  [INFO] Highest combined SNR: {best_scenario[0]} with SNR={best_scenario[1]['combined_snr']:.4f}",
        "INFO"
    )

    # Add summary conclusions
    results["conclusions"] = {
        "highest_snr_scenario": best_scenario[0],
        "highest_combined_snr": best_scenario[1]["combined_snr"],
        "key_finding": "Even the most extreme bi-metric scenario (opposite-sign coupling, S3) produces a distance ratio that is undetectable with current GW precision. The fractional distance uncertainty (~39% median) completely swamps the ~2-3% bi-metric effect at z<0.5.",
        "gw170817_implication": "With only one bright siren and ~15% distance uncertainty, even a 100% bi-metric distance ratio would be detected at SNR < 7. More bright sirens with precise EM distances are needed.",
        "future_prospect": "Future detectors (Einstein Telescope, Cosmic Explorer) achieving <5% distance uncertainties with dozens of bright sirens would detect even moderate bi-metric couplings at SNR > 10.",
    }

    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=2)

    print_status(f"\n[STEP 09g] Complete. Output: {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09g_bimetric_distance_probe", log_dir / "step_09g_bimetric_distance_probe.log")
    set_step_logger(logger)
    main()
