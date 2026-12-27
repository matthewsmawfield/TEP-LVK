"""Count-conditioned O4c population comparison. No catalogue-median likelihood."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.steps import step_09n_mass_population as cosmology

DATA = ROOT / "data/gwtc6_o4c/hierarchy"
OUT = ROOT / "results/outputs/step_10d_o4c_hierarchy.json"
MODES = {
    "GR": 0,
    "k-1": -1,
    "k-2": -2,
    "k-3": -3,
    "TEP0": 0.0,
    "TEP0.1": 0.1,
    "TEP0.25": 0.25,
    "identity": 1 / 3,
}


def read_inputs(intervals=None):
    with (DATA.parent / "o4c_inventory.csv").open() as f:
        inv_rows = list(csv.DictReader(f))
    names = [
        r["name"]
        for r in inv_rows
        if r["candidate_for_holdout"] == "True"
    ]
    assert len(names) == len(set(names)) == 66
    if intervals:

        def included(t):
            return any(a <= t < b for a, b in intervals)

        names = [
            r["name"]
            for r in inv_rows
            if r["name"] in names and included(float(r["gps"]))
        ]
    cols = []
    hashes = {}
    for n in names:
        p = DATA / (n + ".npz")
        hashes[n] = hashlib.sha256(p.read_bytes()).hexdigest()
        with np.load(p) as v:
            prior = str(v["prior"])
            if not all(
                term in prior
                for term in (
                    "UniformInComponentsChirpMass",
                    "UniformInComponentsMassRatio",
                    "UniformSourceFrame",
                    "Planck15",
                )
            ):
                raise ValueError((n, prior))
            cols.append(
                np.array(
                    [
                        v[k]
                        for k in ["mass_1", "mass_2", "luminosity_distance", "redshift"]
                    ]
                )
            )
    inj = np.load(DATA / "injections.npz")
    hashes["injections"] = hashlib.sha256(
        (DATA / "injections.npz").read_bytes()
    ).hexdigest()
    if intervals:
        mask = np.logical_or.reduce(
            [(inj["gps"] >= a) & (inj["gps"] < b) for a, b in intervals]
        )
        inj = {k: inj[k][mask] for k in inj.files}
    return names, cols, inj, hashes


def prepare(cols, inj, split=None, extend=False):
    # The component-mass PE prior is flat in detector masses. Use the same
    # source-time volume element in catalogue coordinates under every model.
    sl = slice(None) if split is None else slice(split, None, 2)
    m1, m2, d, z = np.concatenate([c[:, sl] for c in cols], axis=1)
    ix = np.repeat(np.arange(len(cols)), [c[:, sl].shape[1] for c in cols])
    n = len(m1)
    m1, m2, d, z = [
        np.r_[a, inj[k][sl]] for a, k in zip((m1, m2, d, z), ("m1", "m2", "d", "z"))
    ]
    base = np.r_[np.ones(n), inj["weight"][sl]]
    # Restrict the common distance domain to the invertible tabulated branch.
    ix = np.r_[ix, np.full(len(m1) - n, len(cols))]
    dg, zgrid = cosmology._DGW_GRID, cosmology._Z_GRID
    if extend:
        from scipy.integrate import cumulative_trapezoid

        extra = np.geomspace(21.0, 10001.0, 4000)
        inv = 1 / np.sqrt(cosmology.OM_CAT * extra**3 + 1 - cosmology.OM_CAT)
        radial = dg[-1] + 299792.458 / cosmology.H0_CAT * cumulative_trapezoid(
            inv, extra
        )
        dg = np.r_[dg, radial]
        zgrid = np.r_[zgrid, extra[1:] - 1]
    ok = (d <= dg[-1]) & (d > 0) & (m1 >= m2) & (m2 > 0) & (base > 0)
    if not np.isfinite([m1, m2, d, z, base]).all():
        raise ValueError("Nonfinite inputs")
    q = m2 / m1
    # |d(m2,q)/d(m1,m2)| = q^2/m2.
    return (
        ix[ok],
        m2[ok],
        1 + z[ok],
        1 + np.interp(d[ok], dg, zgrid),
        q[ok],
        (base * q * q / m2)[ok],
    )


def compare(
    data, mode, floor=5.0, qpower=1.0, bins=800, fine=False, wide=False, native=False
):
    ix, m, z, t, q, base = data
    k = MODES[mode]
    j = (
        t ** (1 - 3 * k)
        if mode.startswith("TEP") or mode == "identity"
        else z ** (-1.0 - k)
    )
    if native and mode.startswith("TEP"):
        # For D=comoving radius on the adopted TEP branch, dVc/dD ~ D^2.
        # Convert the common reference rate measure into D^2/(1+z_T).
        dz = np.gradient(cosmology._DL_GRID, cosmology._Z_GRID)
        dp = np.interp(z - 1, cosmology._Z_GRID, dz)
        distance = np.interp(z - 1, cosmology._Z_GRID, cosmology._DL_GRID)
        base = base * z**4 * dp / (t * (dp - distance / z))
        z = t
    u = m * j
    # Finite intrinsic mass interval. The mass-law normalization cancels
    # between all N event factors and the Nth power of the selection integral.
    keep = (u >= floor) & (u < 1000)
    edges = np.linspace(np.log(floor), np.log(1000.0), bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    cell = ix[keep] * bins + np.searchsorted(edges[1:], np.log(u[keep]), side="right")
    n = int(ix.max())
    a = np.linspace(0, 4, 17 if fine else 9)
    b = np.geomspace(5, 500, 17 if fine else 9)
    gammas = np.arange(
        -6 if wide else -4, 10.01 if wide else 6.01, 0.5 if fine else 1.0
    )
    shape = np.exp(-a[:, None, None] * mids - np.exp(mids) / b[None, :, None]).reshape(
        -1, bins
    )
    rows = []
    by_event = []
    best = None
    for g in gammas:
        w = (base * j * q**qpower * z**g)[keep]
        hist = np.bincount(cell, weights=w, minlength=(n + 1) * bins).reshape(
            n + 1, bins
        )
        totals = np.einsum("ij,kj->ik", hist, shape)
        if np.any(totals <= 0):
            raise ValueError("No population support for an event")
        ll = np.log(totals[:-1]).sum(axis=0) - n * np.log(totals[-1])
        by_event.append(np.log(totals[:-1] / totals[-1]))
        rows.append(ll.reshape(len(a), len(b)))
        h = ll.argmax()
        if best is None or ll[h] > best[0]:
            weights = w * shape[h, cell % bins]
            sums = np.bincount(ix[keep], weights=weights)
            ess = sums**2 / np.bincount(ix[keep], weights=weights**2)
            best = (
                float(ll[h]),
                float(a[h // len(b)]),
                float(b[h % len(b)]),
                float(g),
                ess,
                np.log(sums[:-1]) - np.log(sums[-1]),
            )
    # Uniform quadrature in alpha, log beta and rate exponent, trapezoidal endpoints.
    rows = np.array(rows)

    def quad(n):
        weights = np.ones(n)
        weights[[0, -1]] = 0.5
        return np.log(weights / weights.sum())

    profile = logsumexp(
        rows + quad(len(a))[None, :, None] + quad(len(b))[None, None, :], axis=(1, 2)
    )
    joint = (
        rows
        + quad(len(a))[None, :, None]
        + quad(len(b))[None, None, :]
        + quad(len(gammas))[:, None, None]
    )
    per_event = np.stack(by_event, axis=1).reshape(n, -1)
    loo = logsumexp(joint) - logsumexp(joint.ravel()[None, :] - per_event, axis=1)
    posterior = np.exp(joint - logsumexp(joint))
    return dict(
        max_rate_edge_weight=float(posterior[-1].sum()),
        loo_total=float(loo.sum()),
        loo_events=loo.tolist(),
        log_integral=float(logsumexp(profile + quad(len(gammas)))),
        fixed_rate=float(profile[np.argmin(abs(gammas))]),
        profile=best[0],
        alpha=best[1],
        beta=best[2],
        gamma=best[3],
        injection_ess=float(best[4][-1]),
        min_event_ess=float(min(best[4][:-1])),
        median_event_ess=float(np.median(best[4][:-1])),
        event_scores=best[5].tolist(),
    )


def run(cols, inj, split=None, extend=False, **kw):
    data = prepare(cols, inj, split, extend)
    res = {mode: compare(data, mode, **kw) for mode in MODES}
    for k in ["log_integral", "fixed_rate", "profile", "loo_total"]:
        assert abs(res["identity"][k] - res["k-1"][k]) < 1e-8
        ref = res["GR"][k]
        for r in res.values():
            r[k] -= ref
    for field in ("event_scores", "loo_events"):
        ref = np.array(res["GR"][field])
        for r in res.values():
            r[field] = (np.array(r[field]) - ref).tolist()
    return res


def main():
    manifest = json.loads((DATA / "selection.json").read_text())
    intervals = (
        json.loads((DATA / "windows.json").read_text())
        if (DATA / "windows.json").exists()
        else [[1422118818, 1447516818]]
    )
    assert all(1422118818 <= a < b <= 1447516818 for a, b in intervals)
    if manifest.get("first_gps", 0) > min(a for a, b in intervals):
        raise ValueError("Incomplete injection interval")
    names, cols, inj, hashes = read_inputs(intervals)
    assert names and len(inj["d"])
    print("events", len(names), "injections", len(inj["d"]), flush=True)
    out = dict(
        events=names,
        windows=intervals,
        selection=manifest,
        below_antenna=int(
            np.sum(
                inj["m2"]
                <= json.loads(next(OUT.parent.glob("step_10_gwtc*.json")).read_text())[
                    "conditional_calibration"
                ]["threshold"]
                * inj["d"] ** 1.2
                * (2.68 / 4) ** 1.2
            )
        ),
        input_sha256=hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        n_injections=len(inj["d"]),
        sample_counts=[c.shape[1] for c in cols],
        scope="O4c standalone, conditional on count and matched catalogue-coordinate rate family. Differences relative to stationary GR. No independent confirmation.",
    )
    for name, kw in [
        ("main", dict(fine=True, bins=1600)),
        ("coarse", {}),
        ("mass_grid", dict(bins=3200, fine=True)),
        ("wide_rate", dict(wide=True, fine=True)),
        ("extended_distance", dict(extend=True, fine=True)),
        ("native_volume", dict(native=True, fine=True)),
        ("even", dict(split=0)),
        ("odd", dict(split=1)),
        ("low_floor", dict(floor=3.0)),
        ("flat_q", dict(qpower=0.0)),
        ("equal_mass_weight", dict(qpower=3.0)),
    ]:
        out[name] = run(cols, inj, **kw)
        print(
            name,
            {k: round(v["log_integral"], 2) for k, v in out[name].items()},
            flush=True,
        )
    extra = DATA / "GW250207_115645.npz"
    if len(names) == 66:
        with np.load(extra) as v:
            assert all(
                t in str(v["prior"])
                for t in (
                    "UniformInComponentsChirpMass",
                    "UniformInComponentsMassRatio",
                    "UniformSourceFrame",
                    "Planck15",
                )
            )
            allcols = cols + [
                np.array(
                    [
                        v[k]
                        for k in ("mass_1", "mass_2", "luminosity_distance", "redshift")
                    ]
                )
            ]
        out["all67"] = run(allcols, inj, fine=True)
        out["extra_event_sha256"] = hashlib.sha256(extra.read_bytes()).hexdigest()
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
