"""Conditional predictive calibration for the F22 mass-only diagnostic."""

import numpy as np
from scipy.optimize import minimize


def logsumexp(f, axis):
    peak = f.max(axis=axis, keepdims=True)
    return peak.squeeze(axis) + np.log(np.exp(f - peak).sum(axis=axis))


def design(events, envelope, theta, resolution, coupled=False):
    z, zt, mass, d = np.array(
        [[e[k] for k in ("z_L", "z_T", "mc", "d")] for e in events]
    ).T
    md = mass * (1 + z)
    # The catalogue inclusion rule cannot change antenna response.
    scale = envelope * d**1.2
    upper = 100 * np.maximum(scale, 5 * (1 + z))
    if coupled:
        scale = np.maximum(scale, 5 * (1 + z))
    lower = np.maximum(5 * (1 + z), scale * (theta / 4) ** 1.2)
    if (
        not np.isfinite([z, zt, mass, d]).all()
        or np.any(d <= 0)
        or np.any(md < lower)
        or np.any(md > upper)
    ):
        raise ValueError("Observation outside selection support")
    # Integrate in log detector mass. Both hypotheses condition on exactly
    # the same catalogue cut and orientation efficiency, including at low z.
    step = np.log(upper / lower) / resolution
    grid = lower[:, None] * np.exp(step[:, None] * (np.arange(resolution) + 0.5))
    x = theta * (grid / scale[:, None]) ** (-5 / 6)
    logw = np.log(grid * step[:, None] * (4 - x) ** 4 * (1 + x) / 256)
    return z, zt, md, grid, logw


def model(train, test, mode, eps=0.0):
    def terms(data):
        z, zt, m, g, w = data
        j = {
            "GR": 1 / (1 + z),
            "drift": np.ones_like(z),
            "k_minus2": 1 + z,
            "k_minus3": (1 + z) ** 2,
            "TEP": (1 + zt) ** (1 - 3 * eps),
        }[mode]
        u = g * j[:, None]
        return j, np.log(u), u / 50, w + np.log(j[:, None])

    j, l, u, w = terms(train)
    obs = train[2] * j

    def loss(par):
        a, b = par
        f = w - a * l - b * u
        norm = logsumexp(f, axis=1)
        weights = np.exp(f - norm[:, None])
        grad = [
            np.log(obs).sum() - (weights * l).sum(),
            (obs / 50).sum() - (weights * u).sum(),
        ]
        return (a * np.log(obs) + b * obs / 50 + norm).sum(), np.array(grad)

    fit = minimize(
        loss,
        [1.6, 1.4],
        jac=True,
        method="SLSQP",
        bounds=[(1, None), (1e-6, 25)],
        options={"ftol": 1e-10},
    )
    if not fit.success:
        raise RuntimeError(str(fit))
    a, b = fit.x
    j, l, u, w = terms(test)
    norm = logsumexp(w - a * l - b * u, axis=1)

    def score(m):
        mass = m * j
        return np.log(j) - a * np.log(mass) - b * mass / 50 - norm

    return score, np.exp(w - a * l - b * u - norm[:, None]), [float(a), float(50 / b)]


def calibrate(lo, hi, A, theta, eps, draws=50000, resolution=2048, seed=20261224, coupled=False):
    tr, te = [design(ev, A, theta, resolution, coupled) for ev in (lo, hi)]
    fits = [model(tr, te, "TEP", e) for e in eps]
    out = {
        "draws": draws,
        "seed": seed,
        "quadrature_nodes": resolution,
        "threshold": float(A),
        "conditioning": "Fixed distances, catalogue redshifts, fitted training parameters and selection. No PE uncertainty.",
        "event_names": [e["name"] for e in hi],
        "epsilon": list(eps),
        "tep_fits": [f[2] for f in fits],
    }
    for mode in ("GR", "drift", "k_minus2", "k_minus3"):
        base, probs, pars = model(tr, te, mode)
        rng = np.random.default_rng(seed)
        samples = np.stack(
            [
                g[np.searchsorted(np.cumsum(p), rng.random(draws)).clip(max=len(g) - 1)]
                for g, p in zip(te[3], probs)
            ],
            axis=1,
        )
        ref = base(samples)
        results = []
        for e, (score, _, _) in zip(eps, fits):
            obs = score(te[2]) - base(te[2])
            delta = score(samples) - ref
            results.append((obs, delta.sum(axis=1), (delta > 0).sum(axis=1)))
        best = np.max([r[1] for r in results], axis=0)
        most = np.max([r[2] for r in results], axis=0)

        def tail(sim, x):
            return (1 + int(np.count_nonzero(sim >= x))) / (draws + 1)

        table = {}
        for e, (obs, totals, counts) in zip(eps, results):
            w = int(sum(obs > 0))
            table[str(e)] = {
                "delta_log_score": float(obs.sum()),
                "wins": w,
                "expected_wins": float(counts.mean()),
                "score_p": tail(totals, obs.sum()),
                "wins_p": tail(counts, w),
                "scan_score_p": tail(best, obs.sum()),
                "scan_wins_p": tail(most, w),
                "event_deltas": obs.tolist(),
            }
        out[mode] = {"fit": pars, "by_epsilon": table}
    return out


def bootstrap_scores(lo, hi, envelope, theta, epsilon=0.25, draws=1000, seed=20261225):
    """Paired event resampling within splits, refitting each low-z shape."""
    rng = np.random.default_rng(seed)
    training, evaluation = [design(events, envelope, theta, 256) for events in (lo, hi)]
    results = []
    for _ in range(draws):
        idx = rng.integers(len(lo), size=len(lo))
        sample = tuple(column[idx] for column in training)
        held = rng.integers(len(hi), size=len(hi))
        scores = [
            model(sample, evaluation, mode, epsilon)[0](evaluation[2])[held].sum()
            for mode in ("TEP", "GR", "drift")
        ]
        results.append([scores[0] - s for s in scores[1:]])
    return {
        "draws": draws,
        "seed": seed,
        "epsilon": epsilon,
        "fixed_envelope": envelope,
        "quadrature_nodes": 256,
        "percentiles": [2.5, 50, 97.5],
        "delta_log_score": dict(
            zip(
                ("GR", "drift"),
                np.percentile(results, [2.5, 50, 97.5], axis=0).T.tolist(),
            )
        ),
    }
