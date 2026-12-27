"""Regression checks for the corrected GWTC-6/O4c and 303-siren audit artifact."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_o4c_holdout_and_303_siren_boundary_are_correct():
    d = json.loads(
        (
            ROOT / "results" / "outputs" / "step_10_gwtc6_o4c_and_303siren.json"
        ).read_text()
    )
    oos = d["out_of_sample_gwtc6_o4c_mfg_m2_ge_5"]
    c = d["conditional_calibration"]
    assert (
        oos["threshold_A_train"] == oos["threshold_A_o4c"] == round(c["threshold"], 6)
    )
    assert len(c["event_names"]) == len(set(c["event_names"])) == 34
    for mode in ("GR", "drift"):
        rows = c[mode]["by_epsilon"]
        assert len(rows) == len(c["epsilon"]) == 8
        for row in rows.values():
            vals = row["event_deltas"]
            assert len(vals) == 34
            assert abs(sum(vals) - row["delta_log_score"]) < 1e-10
            assert sum(v > 0 for v in vals) == row["wins"]
            for stat in ("wins", "score"):
                assert 0 < row[stat + "_p"] <= row["scan_" + stat + "_p"] <= 1
        assert 20 < rows["0.25"]["expected_wins"] < 23
        assert len(d["paired_bootstrap"]["delta_log_score"][mode]) == 3
    assert c["drift"]["by_epsilon"][str(1 / 3)]["delta_log_score"] == 0
    assert "exact_binomial_p_one_sided" not in json.dumps(oos)
    for key, ladder in d["tiwari_2026_chirp_mass_ladder_o4c"].items():
        assert str(ladder["n_events"]) in key

    cumulative = d["cumulative_gwtc1_to_6_mfg_m2_ge_5"]
    excluded = cumulative["excluded_outside_antenna_support"]
    assert (
        cumulative["n_total"]
        == cumulative["n_low"] + cumulative["n_high"] + len(excluded)
        == 332
    )
    assert not set(excluded).intersection(c["event_names"])
    for key, row in cumulative["TEP_eps_scan"].items():
        assert (
            abs(
                row["ll_high_total"]
                - cumulative["GR_stationary_ll_high"]
                - row["dll_vs_stationary_GR"]
            )
            < 0.0002
        )
    for key, row in oos["TEP_eps_scan"].items():
        match = min(c["epsilon"], key=lambda x: abs(x - row["eps"]))
        calibrated = c["GR"]["by_epsilon"][str(match)]
        assert row["event_wins_vs_GR"] == calibrated["wins"]
        assert abs(row["dll_vs_stationary_GR"] - calibrated["delta_log_score"]) < 0.0001

    xi = d["lvk_303_siren_spectral_xi0_resolution"]
    assert xi["audit_verdict"] == "MODEL_DEPENDENT_COMPARISON_NOT_DIRECT_TEP_TEST"
    assert "(3 eps - 1)" in xi["canonical_tep_bookkeeping"]["detector_mass_law"]
    assert "LogU(0.1, 10)" in xi["lvk_priors_table_12"]["Xi_0"]
    assert "neither corroborates nor falsifies" in xi["defensible_inference"]


def test_refit_and_independent_win_tail():
    """Rebuild the frozen design and compare Monte Carlo to a Poisson-binomial sum."""
    import numpy as np
    from scripts.steps import step_10_gwtc6_o4c_and_303siren as step
    from scripts.steps.o4c_calibration import design, model

    earlier, new, _ = step.load_datasets()
    _, scale = step.s09n.empirical_mdet_min(
        np.array([e["d"] for e in earlier]),
        np.array([e["mc"] * (1 + e["z_L"]) for e in earlier]),
    )
    c = json.loads(step.OUTPUT_PATH.read_text())["conditional_calibration"]
    assert scale == c["threshold"]
    tr = design([e for e in earlier if e["z_L"] < 0.4], scale, step.THETA0_FC, 1024)
    ev = design([e for e in new if e["z_L"] >= 0.4], scale, step.THETA0_FC, 4096)
    score, _, _ = model(tr, ev, "TEP", 0.25)
    for mode in ("GR", "drift", "k_minus2", "k_minus3"):
        ref, probs, _ = model(tr, ev, mode)
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-12)
        row = c[mode]["by_epsilon"]["0.25"]
        np.testing.assert_allclose(
            score(ev[2]) - ref(ev[2]), row["event_deltas"], atol=1e-5
        )
        wins = (score(ev[3].T) > ref(ev[3].T)).T
        dist = np.array([1.0])
        for p in (probs * wins).sum(axis=1):
            dist = np.convolve(dist, [1 - p, p])
        assert abs(dist[row["wins"] :].sum() - row["wins_p"]) < 0.005


def test_taper_quadrature():
    import numpy as np
    from scripts.steps.step_09n_mass_population import _batch_norm, _pl_norm

    v = np.geomspace(5, 400, 31)
    for a in [0.000001, 0.5, 1, 2, 6, 19]:
        for b in [1.1, 5, 35, 200, 50000]:
            np.testing.assert_allclose(
                _batch_norm(a, b, v),
                [_pl_norm(a, b, m) for m in v],
                rtol=1e-8,
                atol=1e-220,
            )


def test_manuscript_matches_generated_results():
    import hashlib

    outputs = ROOT / "results/outputs"
    manuscript = next(ROOT.glob("F22-*.md")).read_text()
    step = json.loads(next(outputs.glob("step_10_gwtc*.json")).read_text())
    for name, digest in step["code_sha256"].items():
        assert (
            hashlib.sha256((ROOT / "scripts/steps" / name).read_bytes()).hexdigest()
            == digest
        )
    for mode in ("GR", "drift", "k_minus2", "k_minus3"):
        row = step["conditional_calibration"][mode]["by_epsilon"]["0.25"]
        assert f"{abs(row['delta_log_score']):.3f}" in manuscript
        if mode in ("GR", "drift"):
            assert f"{row['scan_score_p']:.5f}" in manuscript
    hard = json.loads(next(outputs.glob("step_10b*.json")).read_text())
    for v in hard.values():
        assert f"{v['high_GR']['delta']:.3f}" in manuscript
    control = json.loads(next(outputs.glob("step_09o*.json")).read_text())
    threshold = control["magnitude_analysis"]["real_dll_eps025_m2_ge_5"]
    counts = [
        sum(x >= threshold for x in v["dll_eps025_per_catalog"])
        for k, v in control["scenarios"].items()
        if k.startswith("gr_")
    ]
    assert (
        f"{counts[0]}, {counts[1]} and {counts[2]} of the respective GR simulations"
        in manuscript
    )


def test_catalog_cut_does_not_raise_antenna_scale():
    import numpy as np
    from scripts.steps.o4c_calibration import design

    event = dict(z_L=.1, z_T=.12, mc=8., d=300.)
    grid, logw = design([event], .00167, 2.68, 256)[3:]
    x = 2.68 * (grid / (.00167 * event["d"]**1.2))**(-5/6)
    efficiency = np.exp(logw) / (grid * np.log(100) / 256)
    np.testing.assert_allclose(efficiency, (4-x)**4 * (1+x)/256)
    assert grid.min() >= 5 * (1+event["z_L"])
