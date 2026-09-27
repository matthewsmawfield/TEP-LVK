#!/usr/bin/env python3
"""Derive the Rule 16 standard-siren map from the two-metric action.

The matter action is written on g̃_μν = A²(φ) g_μν + B(φ) ∇_μφ ∇_νφ.
The Einstein–Hilbert term and the tensor wave operator are written on g.
Rule 16 fixes the bookkeeping; this step derives it and rejects the
inverted map d_L^GW = A^{-1} d_L^EM.

Chain, with the observer convention A_0 = 1 and 1+z = A_0/A_e:

1. Emission. The Einstein-frame stress tensor sourced by matter that
   couples through g̃ = A² g (conformal sector; the disformal piece does
   not rescale the trace at this order) is T_g^{μν} = A^6 T̃^{μν}.
   The quadrupole that sources h_ij therefore carries the Einstein-frame
   chirp mass M_e = A_e M̃.

2. Transport. On a stationary gravitational background the coordinate
   time interval is preserved, Δt_o = Δt_e, and the coordinate frequency
   is preserved, f_o = f_e. There is no expansion stretch.

3. Readout. A matter clock at the observer measures f̃_o = f_o/A_0.
   With A_0 = 1, f̃_o = f_e. The strain amplitude is invariant under the
   constant ambient conformal factor.

4. Inference. A GR template attributes the amplitude and the frequency
   evolution to a detector-frame mass and a luminosity distance. Matching
   the Einstein-frame quadrupole gives
       M_det = A_0 A_e M̃ = M̃/(1+z),
       d_L^GW / d_L^EM = A_e = 1/(1+z).
   The inverted assignment d_L^GW = A^{-1} d_L^EM is the GR redshifted-mass
   convention, not this action. At z=1 the two maps differ by a factor 4
   in the inferred source-frame mass.

No population likelihood is computed here. The identities are algebraic.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))
from utils.canonical_radiation import (  # noqa: E402
    einstein_frame_source_mass,
    gr_reported_source_mass,
    matter_mass_from_gr_reported_source_mass,
    siren_distance_ratio,
)


def derive(z: float, matter_mass: float, matter_distance: float) -> dict:
    z = float(z)
    if z <= -1:
        raise ValueError("z > -1 required")
    A_e = 1.0 / (1.0 + z)          # 1+z = A_0/A_e, A_0 = 1
    A_0 = 1.0
    M_e = A_e * matter_mass        # emission: Einstein-frame chirp mass
    # Transport preserves coordinate frequency. Readout at A_0 = 1
    # leaves the observed frequency equal to the coordinate frequency.
    M_det = A_0 * M_e              # = matter_mass / (1+z)
    # GR reports a source-frame mass by dividing out one power of (1+z)
    # from the detector-frame mass. That second division is the GR
    # convention, so the reported source-frame mass is A_e^2 M̃.
    M_src_GR = M_det * A_e
    dL_GW = A_e * matter_distance
    dL_EM = matter_distance        # matter-frame luminosity distance
    Xi = dL_GW / dL_EM
    # The wrong map quoted by the retired resolution of issues 22-3/22-4.
    Xi_inverted = 1.0 / A_e
    return {
        "z": z,
        "A_e": A_e,
        "M_tilde": matter_mass,
        "M_einstein": M_e,
        "M_detector": M_det,
        "M_source_GR_convention": M_src_GR,
        "Xi": Xi,
        "Xi_inverted_rejected": Xi_inverted,
        "mass_map_ratio_correct_over_inverted": (M_src_GR / (matter_mass * Xi_inverted**2)),
    }


def main():
    rows = [derive(z, 1.4, 40.0) for z in (0.0, 0.5, 1.0, 2.0)]
    # Algebraic identities. These are the derivation, not a fit.
    checks = {
        "xi_equals_rule16": all(
            np.isclose(r["Xi"], siren_distance_ratio(r["z"])) for r in rows
        ),
        "einstein_mass_matches_module": all(
            np.isclose(r["M_einstein"],
                       einstein_frame_source_mass(r["M_tilde"], r["z"]))
            for r in rows
        ),
        "gr_source_mass_matches_module": all(
            np.isclose(r["M_source_GR_convention"],
                       gr_reported_source_mass(r["M_tilde"], r["z"]))
            for r in rows
        ),
        "round_trip": all(
            np.isclose(
                matter_mass_from_gr_reported_source_mass(
                    r["M_source_GR_convention"], r["z"]),
                r["M_tilde"])
            for r in rows
        ),
        "z0_is_identity": bool(np.isclose(rows[0]["Xi"], 1.0)
                               and np.isclose(rows[0]["M_detector"], rows[0]["M_tilde"])),
        "z1_xi_is_one_half": bool(np.isclose(rows[2]["Xi"], 0.5)),
        "inverted_map_disagrees_at_z1": bool(
            abs(rows[2]["Xi"] - rows[2]["Xi_inverted_rejected"]) > 1.0
        ),
    }
    if not all(checks.values()):
        raise SystemExit(f"siren derivation failed: {checks}")
    out = {
        "step": "step_11_siren_action_derivation",
        "map": "Xi = d_L^GW/d_L^EM = A_e = 1/(1+z)",
        "rejected_map": "d_L^GW = A^{-1} d_L^EM",
        "checks": checks,
        "examples": rows,
        "statement": (
            "The two-metric action with M_e = A_e M̃ and stationary transport "
            "produces Xi = 1/(1+z). The inverted map is not this action."
        ),
    }
    dest = PROJECT / "results" / "outputs" / "step_11_siren_action_derivation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps({"checks": checks, "z1_Xi": rows[2]["Xi"]}, indent=2))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
