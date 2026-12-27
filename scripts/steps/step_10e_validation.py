"""Sensitivity and validation battery for the Step 10e native-population comparison.

Computes, from the same inputs and machinery as step_10e_o4c_native.py:
  1. environmental-tracking structure scan: fixed-epsilon grid and distribution
     variants versus the full Paper 6 ensemble, quantifying the role of the
     environmental dispersion;
  2. rate-depth decomposition: depth-matched control evaluating merger rates at
     z_L rather than z_T (non-physical control isolating the mass-transformation
     cost from the depth-assignment cost);
  3. channel-mixture scan: hierarchical-channel weight sensitivity;
  4. mock injection-recovery validation: synthetic detected catalogs drawn under
     GR0-truth and TEP-truth with posterior spreading under the Bilby
     UniformInComponents + UniformSourceFrame prior convention, scored through
     the full pipeline, testing recovery power and direction in both frames;
  5. pointwise LOO bootstrap (20,000 draws, seeded), drop-3 sensitivity,
     multi-peak vs single-taper comparison, and distance-binned / Spearman
     diagnostics computed directly from step_10e_o4c_native.json.

Outputs: results/outputs/step_10e_validation.json
"""

import csv
import functools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.steps.step_10e_o4c_native import load_samples, build_arrays
from scripts.steps import o4c_native as nat

OUT = ROOT / "results/outputs/step_10e_validation.json"
NATIVE_OUT = ROOT / "results/outputs/step_10e_o4c_native.json"

TILTS = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
MINIMUMS = [0.05, 0.3]

_cached_rates = functools.lru_cache(maxsize=None)(nat.rates)
_DLPRIME_GRID = np.gradient(nat.c._DL_GRID, nat.c._Z_GRID)
_DG_MAX = float(nat.c._DGW_GRID[-1])


def p_ref_uniform_source_frame(d_arr):
    """Bilby UniformSourceFrame distance prior density p_ref(d) in linear d."""
    d_arr = np.asarray(d_arr, dtype=float)
    zl = np.interp(d_arr, nat.c._DL_GRID, nat.c._Z_GRID)
    dlp = np.interp(zl, nat.c._Z_GRID, _DLPRIME_GRID)
    val = (
        (d_arr ** 2)
        * np.maximum(dlp - d_arr / (1.0 + zl), 0.0)
        / (((1.0 + zl) ** 4) * dlp)
    )
    return np.where((d_arr > 0.0) & (d_arr <= _DG_MAX), val, 0.0)


def compute_loo_diagnostics(native_path, names, cols, seed=42, n_draws=20000):
    """Deterministic seeded Section 5.11 pointwise LOO diagnostics."""
    s10e = json.loads(Path(native_path).read_text(encoding="utf-8"))
    ev_names = s10e["events"]
    assert ev_names == list(names), "Event ordering mismatch with step_10e_o4c_native.json"

    # Primary distance column: posterior median luminosity_distance from Step 10e .npz files
    d_post_med = np.array([float(np.median(c[2])) for c in cols], dtype=float)
    # Secondary cross-check: catalog median distance column 'd' from o4c_medians.csv
    med_map = {
        r["name"]: float(r["d"])
        for r in csv.DictReader((ROOT / "data/gwtc6_o4c/o4c_medians.csv").open(encoding="utf-8"))
    }
    d_cat_med = np.array([med_map[n] for n in ev_names], dtype=float)

    def summarize_distance(d_arr, diff):
        rho, pval = spearmanr(d_arr, diff)
        m1 = d_arr < 1500.0
        m2 = (d_arr >= 1500.0) & (d_arr <= 3000.0)
        m3 = d_arr > 3000.0
        return {
            "spearman_rho": float(rho),
            "spearman_p": float(pval),
            "bins_Mpc": {
                "lt_1500": {"n": int(m1.sum()), "mean_diff": float(diff[m1].mean())},
                "1500_to_3000": {"n": int(m2.sum()), "mean_diff": float(diff[m2].mean())},
                "gt_3000": {"n": int(m3.sum()), "mean_diff": float(diff[m3].mean())},
            },
        }

    configs = {}
    for cfg in ["taper_nospin", "taper_spin", "peaks_nospin", "peaks_spin"]:
        pw = s10e[cfg + "_pointwise"]
        diff_gr0 = np.asarray(pw["TEP"], dtype=float) - np.asarray(pw["GR0"], dtype=float)
        diff_grm1 = np.asarray(pw["TEP"], dtype=float) - np.asarray(pw["GR-1"], dtype=float)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(diff_gr0), size=(n_draws, len(diff_gr0)))
        bs = diff_gr0[idx].sum(axis=1)
        ci95 = np.percentile(bs, [2.5, 97.5])
        order = np.argsort(diff_gr0)
        configs[cfg] = {
            "n_events": int(len(diff_gr0)),
            "sum_diff_vs_GR0": float(diff_gr0.sum()),
            "mean_diff_vs_GR0": float(diff_gr0.mean()),
            "n_favoring_tep_vs_GR0": int((diff_gr0 > 0).sum()),
            "n_favoring_tep_vs_GRm1": int((diff_grm1 > 0).sum()),
            "bootstrap_20000": {
                "seed": int(seed),
                "n_draws": int(n_draws),
                "mean": float(bs.mean()),
                "sd": float(bs.std(ddof=1)),
                "ci95": [float(ci95[0]), float(ci95[1])],
                "z_score": float(bs.mean() / bs.std(ddof=1)),
                "p_ge_0": float(np.mean(bs >= 0.0)),
            },
            "drop_3_lowest": {
                "sum_remaining": float(diff_gr0[order[3:]].sum()),
                "dropped_events": [
                    {"name": ev_names[int(i)], "diff": float(diff_gr0[int(i)])}
                    for i in order[:3]
                ],
            },
            "distance_diagnostics_posterior_median_dL_Mpc": summarize_distance(d_post_med, diff_gr0),
            "distance_diagnostics_catalog_csv_d_Mpc": summarize_distance(d_cat_med, diff_gr0),
        }

    family_comparison = {}
    for spin_tag in ["nospin", "spin"]:
        for model in ["GR0", "TEP"]:
            p = s10e[f"peaks_{spin_tag}"][model]
            t = s10e[f"taper_{spin_tag}"][model]
            family_comparison[f"{model}_{spin_tag}_peaks_minus_taper"] = {
                "delta_logZ": float(p["logZ"] - t["logZ"]),
                "delta_loo": float(p["loo"] - t["loo"]),
            }

    return {
        "source_artifact": "results/outputs/step_10e_o4c_native.json",
        "primary_distance_column": "posterior median of luminosity_distance from data/gwtc6_o4c/hierarchy/<event>.npz (Mpc)",
        "secondary_distance_column": "o4c_medians.csv column d (Mpc)",
        "bootstrap_seed": int(seed),
        "bootstrap_draws": int(n_draws),
        "by_configuration": configs,
        "peaks_minus_taper": family_comparison,
    }


def respond(mode, channel, eps1, eps2, tilt, minimum, data, rate_at_zl=False, f1=1.0, native_volume=True):
    ds, ix, d, m, q, base, s1, s2 = data
    zt, volume = nat.coordinates(d, mode)
    if not native_volume:
        volume = np.ones_like(volume)
    zl = np.interp(d, nat.c._DL_GRID, nat.c._Z_GRID)
    zr, r1, r2 = _cached_rates(0.002, tilt, minimum)
    zrate = zl if rate_at_zl else zt
    rate = np.interp(zrate, zr, r1 if channel == 1 else r2, right=0.0)
    if mode.startswith("GR"):
        eps = [0.0]
        power = -1 - float(mode[2:])
    else:
        eps = eps1 if channel == 1 else [eps2]
    weights = base * volume * rate * q
    natal = lambda a: 12 * (1 - a / 0.99) ** 2 * (a / 0.99)
    rem = lambda a: np.exp(-0.5 * ((a - 0.68) / 0.10) ** 2) * 0.99 / (
        np.sqrt(2 * np.pi) * 0.10 * 0.9990323968
    )
    weights = weights * natal(s2) * (natal(s1) if channel == 1 else rem(s1))
    valid = (weights > 0) & np.isfinite(zt) & (m > 0)
    zz, mm, ww, ixx = [v[valid] for v in (zt, m, weights, ix)]
    bins = 800
    grid = np.geomspace(5, 1000, bins + 1)
    hist = np.zeros((int(ds) + 1, bins))
    for e in eps:
        j = (1 + zz) ** (power if mode.startswith("GR") else 1 - 3 * e)
        u = mm * j
        mask = (u >= 5) & (u < 1000)
        idx = ixx[mask] * bins + np.searchsorted(grid[1:], u[mask], side="right")
        hist += np.bincount(
            idx, weights=(ww * j)[mask], minlength=hist.size
        ).reshape(hist.shape) / len(eps)
    return hist


def evaluate(mode, data, shapeset, eps1=None, eps2=0.08, rate_at_zl=False, f2=0.5, native_volume=True):
    cells = []
    for tilt in TILTS:
        for minimum in MINIMUMS:
            h1 = respond(mode, 1, eps1, eps2, tilt, minimum, data, rate_at_zl, native_volume=native_volume)
            h2 = respond(mode, 2, eps1, eps2, tilt, minimum, data, rate_at_zl, native_volume=native_volume)
            # Linear channel mixture; at f2=0.5 this is 0.5*(h1+h2), whose
            # constant scaling cancels in count conditioning (same comparison).
            t = ((1 - f2) * h1 + f2 * h2) @ shapeset.T
            for s_ in range(t.shape[1]):
                cells.append(t[:, s_])
    return nat.evidence(np.array(cells).T)


def main():
    import time, json
    t0 = time.time()
    print("loading", flush=True)
    names, cols, inj, hashes, s1e, s2e, si = load_samples()
    data = build_arrays(cols, inj, s1e, s2e, si)
    ds, ix, d, m, q, base, s1, s2 = data
    gridm = np.geomspace(5, 1000, 801)
    mids = np.sqrt(gridm[:-1] * gridm[1:])
    shapeset = nat.shapes(mids, "taper")
    host = nat.hosts()
    out = {"inputs": "identical to step_10e_o4c_native", "configuration": "taper_spin"}

    print("GR0 baselines", flush=True)
    g0_native = evaluate("GR0", data, shapeset)
    g0_zl = evaluate("GR0", data, shapeset, rate_at_zl=True)
    out["GR0_logZ_native"] = g0_native["logZ"]
    out["GR0_logZ_depthmatched"] = g0_zl["logZ"]

    # 1. environmental structure scan (native rate depth)
    print("eps scan", flush=True)
    scan = {}
    variants = {
        "full_distribution": host,
        "high_half_distribution": host[8:],
        "fixed_0.15": [0.15],
        "fixed_0.20": [0.20],
        "fixed_0.25": [0.25],
        "fixed_0.30": [0.30],
        "fixed_0.35": [0.35],
        "fixed_0.45": [0.45],
    }
    for label, e1 in variants.items():
        r = evaluate("TEP", data, shapeset, eps1=e1)
        scan[label] = {
            "logZ_rel_GR0": r["logZ"] - g0_native["logZ"],
            "loo_rel_GR0": r["loo"] - g0_native["loo"],
        }
        print(" ", label, round(scan[label]["logZ_rel_GR0"], 2), flush=True)
    out["environmental_scan"] = scan

    # 2. depth-matched control at key eps values
    print("depth-matched control", flush=True)
    ctrl = {}
    for label, e1 in {
        "fixed_0.20": [0.20],
        "fixed_0.25": [0.25],
        "fixed_0.45": [0.45],
        "full_distribution": host,
    }.items():
        r = evaluate("TEP", data, shapeset, eps1=e1, rate_at_zl=True)
        ctrl[label] = {"logZ_rel_GR0": r["logZ"] - g0_zl["logZ"], "loo_rel_GR0": r["loo"] - g0_zl["loo"]}
        print(" ", label, round(ctrl[label]["logZ_rel_GR0"], 2), flush=True)
    out["depth_matched_control"] = ctrl

    # 3. channel mixture scan
    print("channel mixture", flush=True)
    mix = {}
    for f2 in [0.2, 0.5, 0.8]:
        g0f = evaluate("GR0", data, shapeset, f2=f2)
        rf = evaluate("TEP", data, shapeset, eps1=host, f2=f2)
        mix[str(f2)] = {"logZ_rel_GR0": rf["logZ"] - g0f["logZ"], "loo_rel_GR0": rf["loo"] - g0f["loo"]}
        print(" ", f2, round(mix[str(f2)]["logZ_rel_GR0"], 2), flush=True)
    out["channel_mixture"] = mix

    # 3a. hierarchical-channel tracking sensitivity
    print("eps2 sensitivity", flush=True)
    e2scan = {}
    for e2 in [0.02, 0.08, 0.20, 0.40]:
        r = evaluate("TEP", data, shapeset, eps1=host, eps2=e2)
        e2scan[str(e2)] = {"logZ_rel_GR0": r["logZ"] - g0_native["logZ"], "loo_rel_GR0": r["loo"] - g0_native["loo"]}
        print(" ", e2, round(e2scan[str(e2)]["logZ_rel_GR0"], 2), flush=True)
    out["eps2_scan"] = e2scan

    # 3b. shape-family sensitivity: same configuration, three mass-shape families
    print("shape-family sensitivity", flush=True)
    fams = {}
    for fam in ["taper", "peaks", "flex"]:
        fs = nat.shapes(mids, fam)
        g0f = evaluate("GR0", data, fs)
        rf = evaluate("TEP", data, fs, eps1=host)
        fams[fam] = {
            "n_shapes": int(fs.shape[0]),
            "TEP_logZ_rel_GR0": rf["logZ"] - g0f["logZ"],
            "TEP_loo_rel_GR0": rf["loo"] - g0f["loo"],
        }
        print(" ", fam, round(fams[fam]["TEP_logZ_rel_GR0"], 2), flush=True)
    out["shape_family"] = fams

    # 3c. volume-conversion control: TEP scored without its native volume factor
    print("volume control", flush=True)
    g0_nv = evaluate("GR0", data, shapeset)
    r_nv = evaluate("TEP", data, shapeset, eps1=host, native_volume=False)
    out["volume_control"] = {
        "with_native_volume": float(scan["full_distribution"]["logZ_rel_GR0"]),
        "without_native_volume": float(r_nv["logZ"] - g0_nv["logZ"]),
    }
    print("  with", round(out["volume_control"]["with_native_volume"], 2),
          "without", round(out["volume_control"]["without_native_volume"], 2), flush=True)

    # 3d. peak-tilt interiority: decode the best-fitting hypercell indices
    n_shapes = shapeset.shape[0]
    def decode(r, label):
        idx = r["peak"]
        # cells appended per (tilt, minimum) block, each block shapeset columns
        cells_per_pair = n_shapes
        pair = idx // cells_per_pair
        tilt_idx = pair // len(MINIMUMS)
        return {"tilt_index": int(tilt_idx), "tilt": float(TILTS[tilt_idx]), "n_tilts": len(TILTS),
                "interior": bool(0 < tilt_idx < len(TILTS) - 1)}
    g0_full = evaluate("GR0", data, shapeset)
    r_full = evaluate("TEP", data, shapeset, eps1=host)
    out["peak_tilts"] = {"GR0": decode(g0_full, "GR0"), "TEP": decode(r_full, "TEP")}
    print("  peak tilts", out["peak_tilts"], flush=True)

    # 4. mock injection-recovery validation
    print("mock recovery", flush=True)
    injmask = ix == ds
    di, mi, qi, bi, s1i, s2i = d[injmask], m[injmask], q[injmask], base[injmask], s1[injmask], s2[injmask]
    shape_row = shapeset[4 * 9 + 4]

    def shape_at_arr(u):
        o = np.zeros_like(u)
        ok = (u >= 5) & (u < 1000)
        b = np.searchsorted(gridm[1:], u[ok], side="right")
        o[ok] = shape_row[b]
        return o

    natal = lambda a: 12 * (1 - a / 0.99) ** 2 * (a / 0.99)
    rem = lambda a: np.exp(-0.5 * ((a - 0.68) / 0.10) ** 2) * 0.99 / (
        np.sqrt(2 * np.pi) * 0.10 * 0.9990323968
    )

    def truth_weights(mode):
        z, volume = nat.coordinates(di, mode)
        zr, r1, r2 = nat.rates(0.002, 2.0, 0.05)
        w = np.zeros(len(di))
        for channel, epslist in ((1, host if not mode.startswith("GR") else [0.0]),
                                 (2, [0.08] if not mode.startswith("GR") else [0.0])):
            rate = np.interp(z, zr, r1 if channel == 1 else r2, right=0.0)
            power = -1 - float(mode[2:]) if mode.startswith("GR") else 0.0
            for e in epslist:
                j = (1 + z) ** (power if mode.startswith("GR") else 1 - 3 * e)
                u = mi * j
                contrib = bi * volume * rate * qi * j * shape_at_arr(u) / len(epslist)
                contrib = contrib * natal(s2i) * (natal(s1i) if channel == 1 else rem(s1i))
                w += contrib
        return np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    wt = {md: truth_weights(md) for md in ["GR0", "TEP"]}
    NSAMP = 192

    def supported(s):
        zl = np.interp(di[s], nat.c._DL_GRID, nat.c._Z_GRID)
        ug = mi[s] * (1 + zl) ** -1
        zt = np.interp(di[s], nat.c._DGW_GRID, nat.c._Z_GRID, right=np.inf)
        if not np.isfinite(zt):
            return False
        jt = (1 + zt) ** (1 - 3 * 0.24)
        ut = mi[s] * jt
        return ug > 7 and ut > 7 and ug < 700 and ut < 700

    def make_catalog(mode, n=66, seed=0, sm=0.06, sd=0.14, sq=0.15):
        w = wt[mode]
        rng = np.random.default_rng(seed)
        p = w / w.sum()
        sel = []
        while len(sel) < n:
            cand = rng.choice(len(di), size=n * 2, p=p)
            for c in cand:
                if supported(c):
                    sel.append(c)
                if len(sel) == n:
                    break
        mm, dd, qq, ss1, ss2, ixx, bw = [], [], [], [], [], [], []
        for ei, s in enumerate(sel):
            # Scatter noisy event-level MLEs around truth with widths matching
            # the synthetic likelihood (sm, sd, sq), then draw posterior samples
            # from the log-normal/normal proposal and weight by the exact Bilby
            # UniformInComponents x UniformSourceFrame prior-to-proposal ratio
            # (m2 * d * p_ref_GR(d), normalized per event) so the mock
            # importance weights match the real-PE prior convention without
            # log-normal prior-mismatch bias.
            m_obs = mi[s] * 10 ** (sm * rng.normal(0, 1))
            d_obs = di[s] * 10 ** (sd * rng.normal(0, 1))
            q_obs = np.clip(qi[s] + sq * rng.normal(0, 1), 0.05, 1.0)
            m_ev = m_obs * 10 ** (sm * rng.normal(0, 1, NSAMP))
            d_ev = d_obs * 10 ** (sd * rng.normal(0, 1, NSAMP))
            q_ev = np.clip(q_obs + sq * rng.normal(0, 1, NSAMP), 0.05, 1.0)
            w_ev = m_ev * d_ev * p_ref_uniform_source_frame(d_ev)
            w_ev = w_ev / np.maximum(w_ev.sum(), 1e-300)
            mm.append(m_ev)
            dd.append(d_ev)
            qq.append(q_ev)
            bw.append(w_ev)
            ss1.append(np.clip(s1i[s] + 0.05 * rng.normal(0, 1, NSAMP), 0, 0.99))
            ss2.append(np.clip(s2i[s] + 0.05 * rng.normal(0, 1, NSAMP), 0, 0.99))
            ixx += [ei] * NSAMP
        mev_m = np.concatenate(mm); mev_d = np.concatenate(dd); mev_q = np.concatenate(qq)
        mev_s1 = np.concatenate(ss1); mev_s2 = np.concatenate(ss2); ixev = np.array(ixx)
        mev_w = np.concatenate(bw)
        return (n, ixev, mev_d, mev_m, mev_q, mev_w, mev_s1, mev_s2)

    # Precompute the injection-only selection row once per mode (bit-identical
    # to concatenating the identical 412,687 injections onto every mock catalog).
    inj_only = (0, np.zeros(len(di), dtype=int), di, mi, qi, bi, s1i, s2i)
    inj_sel = {}
    for mode in ["GR0", "GR-1", "TEP"]:
        sel_cells = []
        for tilt in TILTS:
            for minimum in MINIMUMS:
                h1 = respond(mode, 1, host if mode == "TEP" else None, 0.08, tilt, minimum, inj_only)
                h2 = respond(mode, 2, host if mode == "TEP" else None, 0.08, tilt, minimum, inj_only)
                sel_cells.append(((h1 + h2) @ shapeset.T)[0])
        inj_sel[mode] = np.concatenate(sel_cells)

    def score(data_mock, mode):
        ev_cells = []
        for tilt in TILTS:
            for minimum in MINIMUMS:
                h1 = respond(mode, 1, host if mode == "TEP" else None, 0.08, tilt, minimum, data_mock)[:-1]
                h2 = respond(mode, 2, host if mode == "TEP" else None, 0.08, tilt, minimum, data_mock)[:-1]
                ev_cells.append((h1 + h2) @ shapeset.T)
        T = np.vstack([np.hstack(ev_cells), inj_sel[mode][None, :]])
        try:
            return nat.evidence(T)
        except ValueError:
            return None

    # Noise ladder: the discrimination relies on the redshift dependence of the
    # mass transformation, so its power must degrade as distance noise widens.
    # The ladder quantifies that behaviour rather than hiding it at one noise level.
    ladder = {
        "low_noise": dict(sm=0.02, sd=0.04, sq=0.05),
        "half_noise": dict(sm=0.03, sd=0.07, sq=0.08),
        "realistic": dict(sm=0.06, sd=0.14, sq=0.15),
    }
    mock = {}
    for label, noise in ladder.items():
        level = {}
        for truth in ["GR0", "TEP"]:
            rows = []
            for seed in [11, 22, 33]:
                cat = make_catalog(truth, seed=seed, **noise)
                res = {md: score(cat, md) for md in ["GR0", "GR-1", "TEP"]}
                if all(v is not None for v in res.values()):
                    ref = res["GR0"]["logZ"]
                    rows.append({md: res[md]["logZ"] - ref for md in res})
                print(f"  {label} {truth} seed{seed} done", flush=True)
            level[truth] = {
                "n_seeds": len(rows),
                "TEP_minus_GR0": [round(r["TEP"], 2) for r in rows],
                "GR-1_minus_GR0": [round(r["GR-1"], 2) for r in rows],
            }
            if rows:
                level[truth]["TEP_minus_GR0_mean"] = float(np.mean([r["TEP"] for r in rows]))
                level[truth]["GR-1_minus_GR0_mean"] = float(np.mean([r["GR-1"] for r in rows]))
        mock[label] = level
    mock["noise_model"] = {
        "description": "per-sample widths in dex matched to the real posterior catalog (median 0.063 dex mass, 0.147 dex distance, q std 0.189) with matched MLE scatter and exact Bilby UniformInComponents x UniformSourceFrame proposal-to-prior weighting; low and half rungs scale these down",
        "prior_convention": "UniformInComponents x UniformSourceFrame (importance weight m2 * d * p_ref_GR(d) per sample, canceling log-normal proposal density 1/(m2*d))",
        "ladder": {k: v for k, v in ladder.items()},
    }
    out["mock_recovery"] = mock

    # 5. Section 5.11 pointwise LOO bootstrap, drop-3, distance-bin and Spearman diagnostics
    print("LOO diagnostics", flush=True)
    out["loo_diagnostics"] = compute_loo_diagnostics(NATIVE_OUT, names, cols, seed=42, n_draws=20000)

    out["runtime_seconds"] = round(time.time() - t0, 1)
    import json as _json
    OUT.write_text(_json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
