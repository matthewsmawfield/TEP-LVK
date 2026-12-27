"""O4c native-population hierarchical comparison.

Extension of Step 10d: identical event posterior samples, search injections,
selection intervals and count-conditioned likelihood structure, but with the
phenomenological power-law rate factor replaced by the physically computed
merger-rate evolution of each hypothesis:

  - matter proper-time budget on the TEP branch (finite; d_tau = A d_chi/c
    with A = 1/(1+z)), Madau-like birth rate convolved with log-uniform
    delay distributions for first-generation and hierarchical channels;
  - environmental interior-tracking distribution from the Paper 6 Step 14
    mass-size ensemble (channel 1) and dense-environment tracking 0.08
    (channel 2) instead of a universal fixed epsilon;
  - TEP-native static-geometry volume conversion for TEP frames;
  - spin-magnitude PE-prior ratios separating natal from remnant-spin
    populations across the two formation channels;
  - taper, multi-peak and flexible intrinsic secondary-mass spectra.

Both hypotheses are evaluated over identical rate-parameter grids (birth-rate
tilt and minimum delay), identical population-shape families and identical
mass/binning resolution, so the comparison complexity is matched exactly.

Validation gates written into the artifact:
  1. GR self-comparison symmetry (GR0 vs itself exactly zero by construction
     of the referencing, and the identity control GR-1 == TEP epsilon->1/3
     is inherited from Step 10d structure);
  2. finite effective sample sizes in events and injections;
  3. input hashes identical to the Step 10d manifest.

Outputs: results/outputs/step_10e_o4c_native.json
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.steps import step_10d_o4c_hierarchy as h10d
from scripts.steps import o4c_native as nat

DATA = ROOT / "data/gwtc6_o4c/hierarchy"
OUT = ROOT / "results/outputs/step_10e_o4c_native.json"

MODES = ["GR0", "GR-1", "GR-2", "GR-3", "TEP"]
TILTS = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
MINIMUMS = [0.05, 0.3]


def load_samples():
    names, cols, inj, hashes = h10d.read_inputs()
    # Event posterior samples concatenated in exactly the same order as
    # step_10d prepare(); spins aligned sample-by-sample.
    s1e, s2e = [], []
    manifest = json.load(open(DATA / "spin_manifest.json"))["files"]
    for n in names:
        target = DATA / "spin" / (n + ".npz")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == manifest[n], f"spin file hash mismatch for {n}"
        sp = np.load(target)
        s1e.append(np.asarray(sp["a1"]))
        s2e.append(np.asarray(sp["a2"]))
    si = np.load(DATA / "spin_injections.npz")
    return names, cols, inj, hashes, s1e, s2e, si


def build_arrays(cols, inj, s1e, s2e, si):
    # Mirror step_10d prepare(): events then injections, with the same
    # validity mask and the same Jacobians, so the mass bookkeeping is
    # bit-compatible; spin magnitudes ride along for channel separation.
    m1 = np.concatenate([c[0] for c in cols])
    m2 = np.concatenate([c[1] for c in cols])
    d = np.concatenate([c[2] for c in cols])
    z = np.concatenate([c[3] for c in cols])
    s1 = np.concatenate(s1e)
    s2 = np.concatenate(s2e)
    nev = len(m1)
    ix = np.repeat(np.arange(len(cols)), [c.shape[1] for c in cols])
    m1 = np.r_[m1, inj["m1"]]
    m2 = np.r_[m2, inj["m2"]]
    d = np.r_[d, inj["d"]]
    z = np.r_[z, inj["z"]]
    s1 = np.r_[s1, si["a1"]]
    s2 = np.r_[s2, si["a2"]]
    base = np.r_[np.ones(nev), inj["weight"]]
    ix = np.r_[ix, np.full(len(m1) - nev, len(cols))]
    dg = h10d.cosmology._DGW_GRID
    ok = (d <= dg[-1]) & (d > 0) & (m1 >= m2) & (m2 > 0) & (base > 0)
    q = m2 / m1
    base = base * q * q / m2
    return (
        len(cols),
        ix[ok],
        d[ok],
        m2[ok],
        q[ok],
        base[ok],
        s1[ok],
        s2[ok],
    )


def run_configuration(data, kind, spin):
    ds, ix, d, m, q, base, s1, s2 = data
    gridm = np.geomspace(5, 1000, 801)
    mids = np.sqrt(gridm[:-1] * gridm[1:])
    shapeset = nat.shapes(mids, kind)
    host = nat.hosts()
    result = {}
    for mode in MODES:
        # Assemble the joint hyperparameter grid cells:
        # (shape index) x (channel-1 fraction implicit in two channels) x tilt x minimum.
        # Channels are combined as a mixture: channel-1 (1G) and channel-2 (hierarchical)
        # responses are summed into the effective detected population response.
        cell_totals = []
        cell_labels = []
        for tilt in TILTS:
            for minimum in MINIMUMS:
                h1 = nat.response(
                    mode, 1, host, spin, tilt, minimum,
                    ds, ix, d, m, q, base, s1, s2,
                )
                h2 = nat.response(
                    mode, 2, host, spin, tilt, minimum,
                    ds, ix, d, m, q, base, s1, s2,
                )
                hist = h1 + h2
                totals = hist @ shapeset.T
                for si_ in range(totals.shape[1]):
                    cell_totals.append(totals[:, si_])
                    cell_labels.append((round(tilt, 2), round(minimum, 2), si_))
        T = np.array(cell_totals).T  # rows: events+selection, cols: grid cells
        result[mode] = nat.evidence(T)
        result[mode]["n_cells"] = len(cell_labels)
    return result


def main():
    t0 = __import__("time").time()
    names, cols, inj, hashes, s1e, s2e, si = load_samples()
    data = build_arrays(cols, inj, s1e, s2e, si)
    print("samples:", len(data[1]), "events:", data[0], flush=True)
    out = {
        "events": names,
        "input_sha256": hashes,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "o4c_native_sha256": hashlib.sha256(
            (ROOT / "scripts/steps/o4c_native.py").read_bytes()
        ).hexdigest(),
        "scope": (
            "O4c native-population comparison. TEP frames use environmental "
            "tracking distributions, native volume conversion and proper-time "
            "delay-convolved merger rates; GR frames use the matched rate family "
            "with stationary or evolving mass bookkeeping. Count-conditioned, "
            "referenced to stationary GR. Validation configuration, first "
            "reduction."
        ),
    }
    for kind in ["taper", "peaks"]:
        for spin in [False, True]:
            key = f"{kind}_{'spin' if spin else 'nospin'}"
            res = run_configuration(data, kind, spin)
            ref = res["GR0"]
            for mode in res:
                res[mode]["logZ_rel_GR0"] = res[mode]["logZ"] - ref["logZ"]
                res[mode]["loo_rel_GR0"] = res[mode]["loo"] - ref["loo"]
            out[key] = {
                m: {k: v for k, v in r.items() if k != "pointwise"} for m, r in res.items()
            }
            out[key + "_pointwise"] = {m: r["pointwise"] for m, r in res.items()}
            print(
                key,
                {m: round(res[m]["logZ_rel_GR0"], 2) for m in res},
                flush=True,
            )
    out["runtime_seconds"] = round(__import__("time").time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
