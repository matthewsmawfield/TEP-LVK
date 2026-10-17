#!/usr/bin/env python3
"""
TEP-LVK Step 07e — Conformal-Amplitude Scan (Bound, not Benchmark)

Motivation (issue 22-3). The primary model comparison anchors the
deviation amplitude phi_0 = +0.013 to a retired lab-sector convention.
That provenance is a weakness only so long as the headline test is a
fixed template: a fixed template tests one arbitrary point.  This step
converts the comparison into a measurement by scanning phi_0 directly
on the real standard-siren sample and reporting where the data begin to
exclude the conformal template — the first GW-sector bound on the
deviation amplitude, with the corpus benchmark evaluated as one point
on the scanned axis.

Template (unchanged from the paper's convention):

    A(z) = exp[ beta_A * phi_0 * ((1+z)^n - 1) ],   beta_A = -1

with n fixed to the derived minimum-tracking index (n = 1.0; the
pipeline-derived n_eff = 0.982 of step 09k is reported as a variant —
the low-z likelihood resolves only the drift slope, so the two are
expected to be degenerate).

At each phi_0 the H0 nuisance is profiled on a grid (profile
likelihood); Delta chi^2 is relative to the global minimum on the
scan axis, so the reported intervals are the profile-likelihood bounds
for one parameter.  phi_0 = 0 exactly recovers the LambdaCDM baseline,
so the scan returns Delta chi^2(phi_0 = 0) = the lab-fixed comparison
up to profiling.

Runs on both event samples:
  - independent (PRIMARY, 51 events: GLADE+/DESI host-associated
    redshifts + GW170817; avoids LambdaCDM circularity),
  - full (107 events, secondary diagnostic incl. GWOSC fallback).

Outputs:
  results/outputs/step_07e_amplitude_scan.json
  results/outputs/step_07e_amplitude_scan.csv
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils import error_budget as eb

from core.cosmology import luminosity_distance_lcdm

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = RESULTS_DIR / "step_07e_amplitude_scan.json"
OUTPUT_CSV = RESULTS_DIR / "step_07e_amplitude_scan.csv"

BETA_A = -1.0
PHI0_BENCH = 0.013       # corpus benchmark amplitude (retired lab convention)
N_LAB = 1.0
N_DERIVED = 0.982        # minimum-tracking index, step_09k

_H0_REF = 70.0
_DL_LUT = {}


def dL_ref(z):
    z = float(z)
    if z not in _DL_LUT:
        _DL_LUT[z] = float(luminosity_distance_lcdm(z, _H0_REF, 0.315))
    return _DL_LUT[z]


def load_events():
    path = RESULTS_DIR / "step_04_compute_dl_tep.json"
    if not path.exists():
        raise RuntimeError(f"Step 07e requires {path}; run step 04 first.")
    with open(path) as f:
        data = json.load(f)
    evs = [e for e in data.get("events", [])
           if e.get("d_L_GR_Mpc") is not None
           and (e.get("redshift") is not None
                or e.get("redshift_posterior"))]
    return evs


def prep_event(evt, n):
    """Return (evt, dl_obs, z_arr, w_arr or None) with model-free pieces."""
    dl_obs = float(evt["d_L_GR_Mpc"])
    zp = evt.get("redshift_posterior")
    if zp:
        za = np.array([float(s["redshift"]) for s in zp])
        wa = np.array([float(s["weight"]) for s in zp])
        ok = wa > 0
        # Normalize: raw catalog posterior weights are not unit-summed.
        wa = wa[ok] / wa[ok].sum()
        return evt, dl_obs, za[ok], wa
    return evt, dl_obs, np.array([float(evt["redshift"])]), None


def event_chi2(prepped, dl_model_vals):
    evt, dl_obs, za, wa = prepped
    sigma = np.array([
        eb.event_sigmas(evt, z, m) for z, m in zip(za, dl_model_vals)
    ])
    r2 = -0.5 * ((dl_obs - dl_model_vals) / sigma) ** 2 - np.log(sigma)
    if wa is None:
        return float(-2.0 * r2[0])
    return float(-2.0 * np.logaddexp.reduce(np.log(wa) + r2))


def scan(events, n_index):
    """Profile-chi2 scan of phi0 on the given event list."""
    # Precompute per-event arrays once for this n.
    prepped = []
    for evt in events:
        _, dl_obs, za, wa = prep_event(evt, n_index)
        f = np.power(1.0 + za, n_index) - 1.0       # deviation kernel
        dl_ref = np.array([dL_ref(z) for z in za])  # H0_ref distances
        prepped.append((evt, dl_obs, za, wa, f, dl_ref))

    def chi2_model(H0, phi0):
        tot = 0.0
        for evt, dl_obs, za, wa, f, dl_ref in prepped:
            a = np.exp(BETA_A * phi0 * f)
            dl_mod = a * dl_ref * (_H0_REF / H0)
            sigma = np.array([
                eb.event_sigmas(evt, z, m) for z, m in zip(za, dl_mod)
            ])
            r2 = -0.5 * ((dl_obs - dl_mod) / sigma) ** 2 - np.log(sigma)
            if wa is None:
                tot += -2.0 * r2[0]
            else:
                tot += -2.0 * np.logaddexp.reduce(np.log(wa) + r2)
        return tot

    H0_grid = np.linspace(20.0, 120.0, 201)
    phi0_grid = np.linspace(-1.0, 3.0, 321)

    prof = []
    for phi0 in phi0_grid:
        cvals = np.array([chi2_model(H0, phi0) for H0 in H0_grid])
        i = int(np.argmin(cvals))
        prof.append((float(phi0), float(cvals[i]), float(H0_grid[i])))
    prof = np.array([(p, c, h) for p, c, h in prof])
    chi2_min = float(prof[:, 1].min())
    dchi2 = prof[:, 1] - chi2_min
    i_best = int(np.argmin(dchi2))
    phi_best = float(prof[i_best, 0])
    H0_at_best = float(prof[i_best, 2])

    def crossing(level):
        """Brackets where profile Delta chi2 crosses `level`."""
        below = prof[dchi2 <= level]
        if len(below) == 0:
            return (float("nan"), float("nan"))
        return (float(below[:, 0].min()), float(below[:, 0].max()))

    lo68, hi68 = crossing(1.0)
    lo95, hi95 = crossing(3.84)
    lo997, hi997 = crossing(9.0)

    # chi2 at the corpus benchmark and at the phi0=0 (LambdaCDM) point
    def profiled_at(phi0):
        cvals = np.array([chi2_model(H0, phi0) for H0 in H0_grid])
        return float(cvals.min())

    chi2_bench = profiled_at(PHI0_BENCH)
    chi2_lcdm = profiled_at(0.0)
    H0_lcdm = float(H0_grid[np.argmin(
        [chi2_model(H0, 0.0) for H0 in H0_grid])])
    H0_bench = float(H0_grid[np.argmin(
        [chi2_model(H0, PHI0_BENCH) for H0 in H0_grid])])

    return {
        "n_index": n_index,
        "n_events": len(events),
        "phi0_grid": prof[:, 0].tolist(),
        "profile_chi2": prof[:, 1].tolist(),
        "profile_H0": prof[:, 2].tolist(),
        "chi2_min": chi2_min,
        "phi0_best": phi_best,
        "H0_at_best": H0_at_best,
        "bounds": {
            "68pct": [lo68, hi68], "95pct": [lo95, hi95],
            "997pct": [lo997, hi997],
        },
        "chi2_at_benchmark": chi2_bench,
        "delta_chi2_benchmark_vs_best": chi2_bench - chi2_min,
        "delta_chi2_benchmark_vs_lcdm": chi2_lcdm - chi2_bench,
        "chi2_lcdm": chi2_lcdm,
        "H0_lcdm": H0_lcdm,
        "H0_benchmark": H0_bench,
        "benchmark_inside_68": bool(lo68 <= PHI0_BENCH <= hi68),
        "benchmark_inside_95": bool(lo95 <= PHI0_BENCH <= hi95),
    }


def main():
    print_status("[STEP 07e] Conformal-amplitude scan (bound, not benchmark)...",
                 "PROCESS")

    events_all = load_events()
    indep = [e for e in events_all if e.get("quality") == "independent"]
    if not indep:
        raise RuntimeError("Step 07e: no independent-quality events.")

    print_status(f"  [INFO] independent sample: {len(indep)} events; "
                 f"full sample: {len(events_all)}", "INFO")

    out = {}
    for tag, evs, n in [("independent_n1", indep, N_LAB),
                        ("independent_n0982", indep, N_DERIVED),
                        ("full_n1", events_all, N_LAB)]:
        print_status(f"  [INFO] scanning phi0 grid ({tag}, n={n})...", "INFO")
        res = scan(evs, n)
        out[tag] = res
        b = res["bounds"]
        print_status(
            f"    {tag}: chi2_min={res['chi2_min']:.2f} at "
            f"phi0={res['phi0_best']:+.3f} (H0={res['H0_at_best']:.1f}); "
            f"95% bound [{b['95pct'][0]:+.3f}, {b['95pct'][1]:+.3f}]; "
            f"benchmark dchi2={res['delta_chi2_benchmark_vs_best']:+.3f} "
            f"(inside68={res['benchmark_inside_68']}, "
            f"inside95={res['benchmark_inside_95']})", "INFO")

    # CSV of the primary scan
    import csv
    prim = out["independent_n1"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phi0", "profile_chi2", "profile_H0",
                    "delta_chi2"])
        for p, c, h in zip(prim["phi0_grid"], prim["profile_chi2"],
                           prim["profile_H0"]):
            w.writerow([p, c, h, c - prim["chi2_min"]])

    summary = {
        "step": "step_07e_amplitude_scan",
        "template": "A(z)=exp(beta_A*phi0*((1+z)^n-1)), beta_A=-1",
        "benchmark_phi0": PHI0_BENCH,
        "scans": out,
        "reading": (
            "The lab-fixed benchmark point is evaluated as one point on "
            "the scanned amplitude axis; the reported bounds are the "
            "profile-likelihood constraint of the standard-siren sample "
            "itself — a data-derived bound, not a benchmark-anchored "
            "comparison."),
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print_status(f"  [DONE] wrote {OUTPUT_JSON.name}", "SUCCESS")


if __name__ == "__main__":
    main()
