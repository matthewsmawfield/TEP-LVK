"""Independent checks on population measure, selection and numerical integrals."""

import numpy as np
from scripts.steps import step_10d_o4c_hierarchy as h
from scripts.steps.o4c_injections import reduce_events


def test_selection_boundaries_and_measure():
    fields = [
        "time_geocenter",
        "o4bc_a_far",
        "o4bc_b_far",
        "redshift",
        "luminosity_distance",
        "dluminosity_distance_dredshift",
        "lnpdraw_mass1_source_joint",
        "spin1_magnitude",
        "spin2_magnitude",
        "spin1_polar_angle",
        "spin2_polar_angle",
        "inclination",
        "lnpdraw_inclination",
        "weights",
        "mass1_source",
        "mass2_source",
    ]
    x = np.zeros(5, dtype=[(k, float) for k in fields])
    x["time_geocenter"] = [1422118817, 1422118818, 1447516817, 1447516818, 1422119000]
    x["o4bc_a_far"] = 1
    x["o4bc_b_far"] = [0, 0.5, 0.7, 0, 2]
    x["redshift"] = 1
    x["luminosity_distance"] = 2000
    x["dluminosity_distance_dredshift"] = 3000
    x["spin1_polar_angle"] = x["spin2_polar_angle"] = x["inclination"] = np.pi / 2
    x["lnpdraw_inclination"] = np.log(0.5)
    x["weights"] = 2
    x["mass2_source"] = 20
    n, r = reduce_events(x)
    assert n == 3 and len(r["d"]) == 2
    np.testing.assert_allclose(r["weight"], 4e9)
    np.testing.assert_allclose(r["m2"], 40)


def test_gr_identity_and_importance_invariance():
    rng = np.random.default_rng(120)
    x = np.array(
        [
            rng.uniform(45, 60, 400),
            rng.uniform(8, 35, 400),
            rng.uniform(700, 3000, 400),
            rng.uniform(0.2, 0.4, 400),
        ]
    )
    inj = dict(zip(["m1", "m2", "d", "z"], x))
    inj["weight"] = rng.uniform(0.5, 1.5, 400)
    data = h.prepare([x] * 2, inj)
    a = h.compare(data, "identity")
    b = h.compare(data, "k-1")
    assert a["log_integral"] == b["log_integral"]
    inj["weight"] *= 3
    c = h.compare(h.prepare([x] * 2, inj), "identity")
    np.testing.assert_allclose(c["log_integral"] - a["log_integral"], -2 * np.log(3))
    np.testing.assert_allclose(c["injection_ess"], a["injection_ess"])


def test_catalogue_mass_transform():
    x = np.array([[36.0], [18.0], [1500.0], [0.3]])
    inj = dict(zip(["m1", "m2", "d", "z"], x))
    inj["weight"] = np.ones(1)
    ix, m, z, t, q, w = h.prepare([x], inj)
    np.testing.assert_allclose(q, 0.5)
    np.testing.assert_allclose(w, 0.25 / 18)
    assert (t > z).all()


def test_joint_release_inputs_and_scores():
    import json
    import hashlib

    r = json.loads(h.OUT.read_text())
    names, cols, inj, hashes = h.read_inputs(r["windows"])
    assert (
        hashlib.sha256(
            (h.ROOT / "scripts/steps/step_10d_o4c_hierarchy.py").read_bytes()
        ).hexdigest()
        == r["script_sha256"]
    )
    assert names == r["events"] and len(names) == 66
    assert hashes == r["input_sha256"]
    assert all(c.shape == (4, 1536) for c in cols)
    assert (inj["far"] < 1).all() and len(inj["gps"]) == r["n_injections"]
    assert np.all(np.diff(inj["gps"]) >= 0)
    assert r["selection"]["far_lt_one"] == r["n_injections"]
    for key, row in r["main"].items():
        np.testing.assert_allclose(sum(row["loo_events"]), row["loo_total"], atol=1e-8)
        np.testing.assert_allclose(sum(row["event_scores"]), row["profile"], atol=1e-8)
        assert abs(row["log_integral"] - r["mass_grid"][key]["log_integral"]) < 0.003
    manuscript = next(h.ROOT.glob("F22-*.md")).read_text()
    for k in ["TEP0.25", "k-1", "k-2", "k-3"]:
        row = r["main"][k]
        assert (
            " | ".join(
                f"{row[x]:+.2f}" for x in ["log_integral", "profile", "loo_total"]
            )
            in manuscript
        )
