"""Strict catalogue and training-envelope sensitivity for O4c medians."""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from scripts.steps import step_09n_mass_population as m


def main():
    a = root / "data/gwtc6_o4c"
    s = pd.read_csv(a / "o4c_inventory.csv").merge(
        pd.read_csv(a / "o4c_medians.csv"), on="name", validate="one_to_one"
    )
    s = s[s.candidate_for_holdout].copy()
    assert len(s) == 66 and s[["m2", "chirp", "d", "z"]].notna().all().all()
    old = json.load(open(root / "data/raw/gwtc_combined/gwtc_combined_catalog.json"))[
        "events"
    ]
    output = {}
    for col, k in [("m2", "mass_2_source"), ("chirp", "chirp_mass_source")]:
        train = [
            dict(
                mc=e[k],
                d=e["luminosity_distance"],
                z_L=e.get("redshift") or m._z_of_d(e["luminosity_distance"]),
                z_T=m._z_true_of_d(e["luminosity_distance"]),
            )
            for e in old
            if (e.get(k) or 0) >= 8
            and e.get("luminosity_distance")
            and (e.get("network_matched_filter_snr") or 0) > 0
        ]
        test = s[s[col] >= 8].copy()
        det = test[col] * (1 + test.z)
        threshold = m.empirical_mdet_min(
            np.array([e["d"] for e in train]),
            np.array([e["mc"] * (1 + e["z_L"]) for e in train]),
        )[1]
        train = [
            e for e in train if e["mc"] * (1 + e["z_L"]) >= threshold * e["d"] ** 1.2
        ]
        scores = {}
        for name, kw in [
            ("GR", dict(k_evo=0)),
            ("GR_drift", dict(k_evo=-1)),
            ("TEP", dict(amp=1, eps_track=0.25)),
        ]:
            r = m.run_test(train, 0.4, m_cut_min=8, threshold_A=threshold, **kw)
            f = r["TEP" if name == "TEP" else "GR"]["fit_low"]
            lim = np.maximum(8 * (1 + test.z), r["threshold_A"] * test.d**1.2)
            scale = {
                "TEP": (1 + test.d.map(m._z_true_of_d)) ** 0.25,
                "GR": 1 / (1 + test.z),
                "GR_drift": np.ones(len(test)),
            }[name]
            scores[name] = m.score_events(det * scale, lim * scale, f, scale)
            test[name] = scores[name]
        test["support"] = det >= lim
        print(
            col,
            "train",
            len(train),
            "test",
            len(test),
            "outside threshold",
            sum(~test.support),
        )
        output[col] = {
            "threshold": float(threshold),
            "n_train": len(train),
            "excluded": int(sum(~test.support)),
        }
        for label, sub in [
            ("all", test[test.support]),
            ("high", test[test.support & (test.z >= 0.4)]),
        ]:
            for comparison in ["GR", "GR_drift"]:
                v = sub.TEP - sub[comparison]
                output[col][label + "_" + comparison] = {
                    "n": len(v),
                    "wins": int(sum(v > 0)),
                    "delta": float(v.sum()),
                }
                print(
                    label,
                    len(v),
                    comparison,
                    "delta",
                    round(v.sum(), 3),
                    "event SE",
                    round(v.std() * len(v) ** 0.5, 3),
                    "wins",
                    sum(v > 0),
                )
        test.to_csv(
            root / "results/outputs" / ("filtered_score_" + col + ".csv"), index=False
        )

    (root / "results/outputs/step_10b_o4c_hard_cut.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
