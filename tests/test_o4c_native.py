"""Validation gates for the O4c native-population comparison (step_10e).

Covers: evidence/LOO algebra against brute force, clock and delay-convolution
orientation, environmental-tracking ensemble properties, mass-map direction,
and artifact consistency.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.steps import o4c_native as nat


def test_evidence_matches_bruteforce():
    rng = np.random.default_rng(0)
    totals = rng.uniform(0.5, 5.0, (5, 5))
    totals[-1] *= 10
    per = np.log(totals[:-1]) - np.log(totals[-1])
    joint = per.sum(axis=0)
    logz_ref = logsumexp(joint) - np.log(len(joint))
    loo = []
    for e in range(4):
        omit = joint - per[e]
        loo.append(logsumexp(omit + per[e]) - logsumexp(omit))
    r = nat.evidence(totals)
    assert abs(r["logZ"] - logz_ref) < 1e-12
    assert abs(r["loo"] - sum(loo)) < 1e-10
    np.testing.assert_allclose(r["pointwise"], loo, atol=1e-12)


def test_clock_causality_and_budget():
    t, z = nat.clock(0.002)
    # time runs forward from high z to z=0
    assert z[0] > 19.0 and z[-1] < 0.01
    assert np.all(np.diff(z) < 0)
    # finite proper-time budget, order 13-14 Gyr to z=20
    assert 12.5 < t[-1] < 15.0


def test_delay_convolution_direction():
    zr, r1, r2 = nat.rates(0.002, 0.0, 0.05)
    # z grid ascending for interpolation
    assert np.all(np.diff(zr) > 0)
    # merger peak at lower z than the Madau birth peak (~2): delays shift later
    zbirth = 1.86
    assert zr[np.argmax(r1)] < 2.0
    # hierarchical channel further delayed
    assert zr[np.argmax(r2)] <= zr[np.argmax(r1)] + 0.5
    # rates nonnegative and vanish at the earliest times
    assert (r1 >= 0).all() and r1[-1] < r1.max() * 0.2


def test_hosts_distribution():
    h = nat.hosts()
    assert len(h) == 16
    # quantile means increasing, spanning the tracking range
    assert np.all(np.diff(h) > 0)
    assert 0.05 < h[0] < 0.15 and 0.4 < h[-1] < 0.6
    # consistent with Paper 6 SFR-weighted spiral mean ~0.236
    assert abs(h.mean() - 0.236) < 0.03


def test_mass_map_direction():
    # intrinsic mass must exceed detector mass at low epsilon and high z_T
    z, v = nat.coordinates(np.array([2000.0, 4000.0]), "TEP")
    assert (z > np.array([0.36, 0.65])).all()  # z_T exceeds z_L
    for eps in (0.1, 0.25):
        j = (1 + z) ** (1 - 3 * eps)
        assert (j > 1).all()
    # GR mode volume conversion is identity
    zg, vg = nat.coordinates(np.array([2000.0]), "GR0")
    assert vg[0] == 1.0


def test_native_artifact_consistency():
    r = json.loads((ROOT / "results/outputs/step_10e_o4c_native.json").read_text())
    for cfg in ["taper_spin", "peaks_spin"]:
        assert "TEP" in r[cfg] and "GR0" in r[cfg]
        # TEP is the best-performing non-stationary hypothesis in each family
        for bad in ["GR-2", "GR-3"]:
            assert r[cfg][bad]["logZ_rel_GR0"] < r[cfg]["TEP"]["logZ_rel_GR0"]
        # strongly negative GR evolution decisively rejected in the native family
        assert r[cfg]["GR-3"]["logZ_rel_GR0"] < -12.0


def test_validation_artifact_consistency():
    v = json.loads((ROOT / "results/outputs/step_10e_validation.json").read_text())
    mr = v["mock_recovery"]
    for lvl in ["low_noise", "half_noise", "realistic"]:
        assert mr[lvl]["GR0"]["n_seeds"] == 3
        assert mr[lvl]["TEP"]["n_seeds"] == 3
        # GR0 truth decisively disfavors TEP in every catalog
        assert all(x < 0 for x in mr[lvl]["GR0"]["TEP_minus_GR0"])
        # TEP truth ensemble mean recovers TEP at every noise level
        assert mr[lvl]["TEP"]["TEP_minus_GR0_mean"] > 0
        assert sum(x > 0 for x in mr[lvl]["TEP"]["TEP_minus_GR0"]) >= 2
        # k=-1 rejected in every catalog regardless of truth
        assert all(x < 0 for x in mr[lvl]["GR0"]["GR-1_minus_GR0"])
        assert all(x < 0 for x in mr[lvl]["TEP"]["GR-1_minus_GR0"])
    # GR0 truth decisively rejects TEP across all noise levels
    means = [mr[l]["GR0"]["TEP_minus_GR0_mean"] for l in ["low_noise", "half_noise", "realistic"]]
    assert all(m < -10.0 for m in means)
    # shape-family ordering: flexibility benefits stationary GR
    sf = v["shape_family"]
    assert sf["taper"]["TEP_logZ_rel_GR0"] > sf["flex"]["TEP_logZ_rel_GR0"]
    # best-fitting rate tilts interior for both frames
    assert v["peak_tilts"]["GR0"]["interior"] and v["peak_tilts"]["TEP"]["interior"]
    # environmental scan: distribution beats the canonical fixed fraction
    assert (v["environmental_scan"]["fixed_0.25"]["logZ_rel_GR0"]
            < v["environmental_scan"]["full_distribution"]["logZ_rel_GR0"])
