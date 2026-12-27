"""Reduce LVK Zenodo 22286569 polar real-pipeline mixture to O4c.

Use the published mixture weights and joint mass-redshift-spin draw log
density. Constants independent of population cancel in conditioned ratios.
"""

from pathlib import Path
import hashlib
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/gwtc6_o4c/hierarchy"
MD5 = "b52a53730c0795127d1f834af0a15ad1"


def reduce_events(v):
    far = np.min(
        [v[k] for k in v.dtype.names if k.startswith("o4bc_") and k.endswith("_far")],
        axis=0,
    )
    gps = v["time_geocenter"]
    time = (gps >= 1422118818) & (gps < 1447516818)
    mask = time & (far < 1)
    x = v[mask]
    z = x["redshift"]
    d = x["luminosity_distance"]
    # Source-time comoving volume prior in catalogue coordinates (flat geometry).
    dc = d / (1 + z)
    vol = dc**2 * (x["dluminosity_distance_dredshift"] - dc) / (1 + z) ** 2
    draw = next(k for k in x.dtype.names if k.startswith("lnpdraw_mass1_source"))
    # Isotropic inclinations and spins, uniform spin magnitudes up to 0.99.
    spin = np.ones(len(x))
    for j in [1, 2]:
        spin *= np.sin(x[f"spin{j}_polar_angle"]) * (x[f"spin{j}_magnitude"] <= 0.99)
    inc = 0.5 * np.sin(x["inclination"]) * np.exp(-x["lnpdraw_inclination"])
    # Detector/source two-component mass Jacobian.
    w = x["weights"] * np.exp(-x[draw]) * spin * inc * vol * (1 + z) ** 2
    return int(time.sum()), dict(
        m1=x["mass1_source"] * (1 + z),
        m2=x["mass2_source"] * (1 + z),
        d=d,
        z=z,
        weight=w,
        gps=gps[mask],
        far=far[mask],
    )


def build(path):
    import h5py
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("LVK mixture checksum mismatch")
    pieces = []
    total = 0
    with h5py.File(path) as f:
        events = f["events"]
        for i in range(0, len(events), 100000):
            n, p = reduce_events(events[i : i + 100000])
            total += n
            if n:
                pieces.append(p)
    out = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    assert np.isfinite(out["weight"]).all() and (out["weight"] >= 0).all()
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "injections.npz", **out)
    calibration = json.loads(
        next((ROOT / "results/outputs").glob("step_10_gwtc*.json")).read_text()
    )["conditional_calibration"]
    report = dict(
        md5=MD5,
        record=22286569,
        stored_o4c=total,
        far_lt_one=len(out["d"]),
        below_antenna=int(
            np.sum(
                out["m2"]
                <= calibration["threshold"] * out["d"] ** 1.2 * (2.68 / 4) ** 1.2
            )
        ),
    )
    print(report)
    (OUT / "selection.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
