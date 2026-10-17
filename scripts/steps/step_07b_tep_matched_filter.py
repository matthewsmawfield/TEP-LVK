#!/usr/bin/env python3
"""
TEP-LVK Step 07b — TEP Matched-Filter Statistic

Primary discovery statistic for TEP bi-metric propagation.

For each event with an independent redshift, compute the Hubble-diagram
residual in log-distance space and project it onto the locked TEP template
ln A(z). Under the null (LCDM) the residuals are noise around a constant
offset. Under TEP they carry the redshift-dependent mode ln A(z).

Observable:
    r_i = ln(d_{L,i}^{obs}) - ln(d_L^{LCDM}(z_i; H_0^{LCDM}))

Template:
    t_i = ln A(z_i) = beta * phi_0 * ((1+z_i)^n - 1)

Fit:
    r_i = alpha + gamma * t_i + epsilon_i

Predictions:
    gamma = 1   : locked corpus-sign TEP (phi_0 > 0, A(z) < 1)
    gamma = 0   : LCDM
    gamma = -1  : sign-excluded control (opposite-sign TEP)

We report:
    - gamma_hat and sigma_gamma (from weighted least squares)
    - Z_gamma = gamma_hat / sigma_gamma
    - chi2 for gamma=0, gamma=1, and free gamma
    - likelihood ratios: ln BF(TEP vs LCDM) and ln BF(TEP vs sign-excluded)
    - nonparametric coherence tests (Spearman, Kendall tau, weighted sign)
    - redshift-shuffle null control

Output:
  results/outputs/step_07b_tep_matched_filter.json
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from core import constants as tep_const
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_07b_tep_matched_filter.json"

STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


_DL_CACHE = {}

def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    """Fast luminosity distance using vectorised trapezoidal integration."""
    cache_key = (H0, OmegaM, OmegaL)
    if cache_key not in _DL_CACHE:
        from core.cosmology import CosmologyFLRW
        _DL_CACHE[cache_key] = CosmologyFLRW(H0=H0, Om0=OmegaM, Ode0=OmegaL)
    cosmo = _DL_CACHE[cache_key]
    return cosmo.luminosity_distance(z)


def main():
    print_status("[STEP 07b] Computing TEP matched-filter statistic...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found. Run step 04 first.", "ERROR")
        sys.exit(1)

    # Use ALL events with redshift and dL for the secondary (full-sample) analysis
    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and e.get("redshift") is not None
        and e.get("d_L_GR_Mpc") > 0
        and e.get("redshift") >= 0
    ]

    # PRIMARY: independent-quality events only
    events_indep = [e for e in events_all if e.get("quality") == "independent"]
    # Fallback-only control
    events_fallback = [e for e in events_all if e.get("quality") == "fallback"]

    if not events_indep:
        print_status("  [FAIL] No independent-quality events found.", "ERROR")
        sys.exit(1)

    PHI_0 = 0.013
    N_LAB = 1.0
    BETA_LAB = tep_const.BETA_A

    # Canonical-contract signal transmission per channel from the exact
    # 1/(1+z) shape injected into the stored host-association candidates.
    # If absent, only the optimistic unabsorbed sensitivity is available.
    absorp = load_json_safe(RESULTS_DIR / "step_02b_host_association_systematics.json")
    try:
        byp = absorp["summary"]["canonical_contract"]
        T_POSTMEAN = 1.0 - float(byp["absorbed_fraction_postmean_ensemble"])
        T_POINT = 1.0 - float(byp["absorbed_fraction_point_ensemble"])
        TRANSMISSION_SOURCE = ("step_02b exact 1/(1+z) injection on stored "
                               "candidate lists; not a strain-level injection")
    except (KeyError, TypeError, ValueError):
        T_POSTMEAN, T_POINT = 1.0, 1.0
        TRANSMISSION_SOURCE = ("uncalibrated optimistic no-absorption bound: "
                               "step_02b canonical_contract unavailable")
        print_status("  [WARN] Exact canonical association response missing; "
                     "reporting optimistic T=1 only", "WARN")

    def compute_matched_filter(events, label,
                               posterior_key="redshift_posterior",
                               channel_note=None,
                               transmission=T_POSTMEAN):
        if len(events) < 3:
            return {"status": "underpowered", "n_events": len(events)}

        # Grid-fit LCDM H0 on this sample
        H0_grid = np.linspace(40.0, 120.0, 401)

        def _chi2_lcdm(H0):
            chi2 = 0.0
            for evt in events:
                dl_obs = evt["d_L_GR_Mpc"]
                sigma_dl = evt.get("sigma_dl", evt.get("d_L_frac_uncertainty", 0.15) * dl_obs)
                z = evt["redshift"]
                dl_model = dL_LCDM(z, H0)
                chi2 += ((dl_obs - dl_model) / sigma_dl) ** 2
            return chi2

        chi2_lcdm_vals = np.array([_chi2_lcdm(H0) for H0 in H0_grid])
        H0_lcdm = float(H0_grid[np.argmin(chi2_lcdm_vals)])

        # Vectorized LUTs over the union of posterior-sample redshifts,
        # shared by the primary fit and the weight-shuffle null.
        all_zs = []
        for evt in events:
            z_post = evt.get(posterior_key) if posterior_key else None
            if z_post:
                all_zs.extend(
                    float(s["redshift"]) for s in z_post
                    if s.get("redshift") is not None and s["redshift"] > 0)
        z_hi = max(all_zs) * 1.05 if all_zs else 3.0
        z_lut = np.linspace(1e-4, max(z_hi, 0.2), 4096)
        ln_dl_lut = np.log(dL_LCDM(z_lut, H0_lcdm))
        t_lut = np.log(np.array([
            tep_cosmo.phenomenological_redshift_factor(
                float(zz), PHI_0, N_LAB, BETA_LAB)
            for zz in z_lut]))
        rc_lut = -np.log1p(z_lut)

        # Collect per-event quantities. For dark sirens the host-association
        # redshift posterior is marginalized to first order: the residual and
        # template are posterior-weighted means, and the host-ambiguity
        # variance Var_w[ln d_L(z)] is added to the error budget alongside
        # peculiar-velocity and weak-lensing scatter.
        def _event_stats(evt, wrng=None):
            """Return (z_eff, r, sigma_r, t, rc, name) or None.

            rc is the canonical-contract residual -ln(1+z) under the same
            posterior marginalization. wrng, when given, permutes the
            posterior sample weights within the event (weight-shuffle null).
            """
            dl_obs = evt["d_L_GR_Mpc"]
            if dl_obs <= 0:
                return None

            z_post = evt.get(posterior_key) if posterior_key else None
            got_post = False
            if z_post:
                pairs = [(float(s["redshift"]), float(s["weight"]))
                         for s in z_post
                         if s.get("weight") and s["weight"] > 0
                         and s.get("redshift") is not None and s["redshift"] > 0]
                if pairs:
                    got_post = True
                    zs = np.array([p[0] for p in pairs])
                    ws = np.array([p[1] for p in pairs])
                    if wrng is not None:
                        ws = ws[wrng.permutation(len(ws))]
                    ws = ws / ws.sum()
                    ln_dl_s = np.interp(zs, z_lut, ln_dl_lut)
                    t_s = np.interp(zs, z_lut, t_lut)
                    rc_s = np.interp(zs, z_lut, rc_lut)
                    mu_lndl = float(np.sum(ws * ln_dl_s))
                    r = math.log(dl_obs) - mu_lndl
                    t = float(np.sum(ws * t_s))
                    rc = float(np.sum(ws * rc_s))
                    var_z = float(np.sum(ws * (ln_dl_s - mu_lndl) ** 2))
                    z_eff = float(np.sum(ws * zs))
            if not got_post:
                z = evt["redshift"]
                if z is None or z <= 0:
                    return None
                dl_lcdm = dL_LCDM(z, H0_lcdm)
                if dl_lcdm <= 0:
                    return None
                r = math.log(dl_obs) - math.log(dl_lcdm)
                t = float(np.interp(z, z_lut, t_lut))
                rc = float(-math.log1p(z))
                var_z = 0.0
                z_eff = float(z)

            # Side-aware split-normal GW sigma in log space: the asymmetric
            # bound on the residual side is selected, matching the linear-
            # space convention in error_budget.gw_sigma.
            dl_model_eff = dL_LCDM(z_eff, H0_lcdm)
            frac_lo = evt.get("d_L_frac_lower")
            frac_hi = evt.get("d_L_frac_upper")
            if frac_lo is not None and frac_hi is not None:
                frac_gw = frac_hi if dl_obs > dl_model_eff else frac_lo
            else:
                frac_gw = evt.get("d_L_frac_uncertainty", 0.15)
            sigma_ln_gw = float(frac_gw)  # delta ln(dL) ≈ frac

            frac_pec = tep_const.SIGMA_V_PEC_KM_S / (
                299792.458 * max(z_eff, tep_const.PEC_Z_FLOOR))
            frac_lens = tep_const.LENSING_DL_FRAC_PER_Z * z_eff
            sigma_r = math.sqrt(
                sigma_ln_gw ** 2 + var_z + frac_pec ** 2 + frac_lens ** 2)

            blind = "GWOSC" in str(evt.get("redshift_source") or "")
            return (z_eff, r, sigma_r, t, rc, blind,
                    evt.get("event_name", "unknown"))

        z_list = []
        r_list = []
        sigma_r_list = []
        t_list = []
        rc_list = []
        blind_list = []
        event_names = []

        for evt in events:
            es = _event_stats(evt)
            if es is None:
                continue
            z_eff, r, sigma_r, t, rc, blind, name = es
            z_list.append(z_eff)
            r_list.append(r)
            sigma_r_list.append(sigma_r)
            t_list.append(t)
            rc_list.append(rc)
            blind_list.append(blind)
            event_names.append(name)

        n = len(r_list)
        if n < 3:
            return {"status": "underpowered_after_filter", "n_events": n}

        z_arr = np.array(z_list, dtype=float)
        r_arr = np.array(r_list, dtype=float)
        sigma_r_arr = np.array(sigma_r_list, dtype=float)
        t_arr = np.array(t_list, dtype=float)

        # Weighted least squares: r = alpha + gamma * t
        W = 1.0 / sigma_r_arr ** 2
        sum_w = np.sum(W)
        sum_wt = np.sum(W * t_arr)
        sum_wr = np.sum(W * r_arr)
        sum_wtt = np.sum(W * t_arr ** 2)
        sum_wtr = np.sum(W * t_arr * r_arr)

        det = sum_w * sum_wtt - sum_wt ** 2
        if abs(det) < 1e-20:
            return {"status": "degenerate", "n_events": n}

        alpha_hat = (sum_wtt * sum_wr - sum_wt * sum_wtr) / det
        gamma_hat = (sum_w * sum_wtr - sum_wt * sum_wr) / det

        # Covariance matrix of [alpha, gamma]
        cov_alpha_alpha = sum_wtt / det
        cov_gamma_gamma = sum_w / det
        cov_alpha_gamma = -sum_wt / det

        sigma_gamma = math.sqrt(cov_gamma_gamma)
        sigma_alpha = math.sqrt(cov_alpha_alpha)

        Z_gamma = gamma_hat / sigma_gamma if sigma_gamma > 0 else 0.0

        # ---- Chi2 for specific gamma hypotheses (profile over alpha) ----
        def chi2_for_gamma(gamma_fixed):
            # alpha_hat(gamma) = weighted_mean(r - gamma*t)
            alpha_g = np.sum(W * (r_arr - gamma_fixed * t_arr)) / sum_w
            resid = r_arr - alpha_g - gamma_fixed * t_arr
            return float(np.sum(W * resid ** 2))

        chi2_gamma_0 = chi2_for_gamma(0.0)
        chi2_gamma_1 = chi2_for_gamma(1.0)
        chi2_gamma_neg1 = chi2_for_gamma(-1.0)
        chi2_gamma_free = np.sum(W * (r_arr - alpha_hat - gamma_hat * t_arr) ** 2)

        # ---- Canonical-contract point test ----
        # The corpus's locked siren prediction is Xi(z) = 1/(1+z), i.e. a
        # residual r_c(z) = -ln(1+z), tested directly rather than through
        # the legacy (phi_0, n) template whose amplitude does not match the
        # canonical contract at finite z.
        rc_arr = np.array(rc_list, dtype=float)
        alpha_c = np.sum(W * (r_arr - rc_arr)) / sum_w
        chi2_canonical = float(np.sum(W * (r_arr - alpha_c - rc_arr) ** 2))
        ln_bf_canonical_vs_lcdm = -0.5 * (chi2_canonical - chi2_gamma_0)

        # Likelihood ratios (same dof for gamma=0 vs gamma=1, both have alpha free)
        ln_bf_tep_vs_lcdm = -0.5 * (chi2_gamma_1 - chi2_gamma_0)
        ln_bf_tep_vs_wrong = -0.5 * (chi2_gamma_1 - chi2_gamma_neg1)
        ln_bf_free_vs_lcdm = -0.5 * (chi2_gamma_free - chi2_gamma_0)  # free has 1 extra dof

        # ---- Nonparametric coherence tests ----
        # Spearman correlation between residual and template
        from scipy.stats import spearmanr, kendalltau
        sp_corr, sp_p = spearmanr(r_arr, t_arr)
        kt_corr, kt_p = kendalltau(r_arr, t_arr)

        # Weighted sign test: s_i = sign(residual_i * t_i)
        # Under corpus-sign TEP, high-z events (large |t|, t < 0) should have
        # negative residuals because A(z) < 1 => predicted GW distance < LCDM distance
        resid_free = r_arr - alpha_hat - gamma_hat * t_arr
        # For the sign test, use raw residual (not de-trended) because alpha absorbs the H0 offset
        raw_aligned = (r_arr - alpha_hat) * t_arr
        weighted_positive = float(np.sum(W[raw_aligned > 0])) / float(np.sum(W))

        # ---- Redshift-shuffle null control ----
        rng = np.random.default_rng(42)
        n_shuffle = 1000
        gamma_shuffles = []
        for _ in range(n_shuffle):
            t_shuffled = rng.permutation(t_arr)
            sum_wt_s = np.sum(W * t_shuffled)
            sum_wtt_s = np.sum(W * t_shuffled ** 2)
            sum_wtr_s = np.sum(W * t_shuffled * r_arr)
            det_s = sum_w * sum_wtt_s - sum_wt_s ** 2
            if abs(det_s) > 1e-20:
                gamma_s = (sum_w * sum_wtr_s - sum_wt_s * sum_wr) / det_s
                gamma_shuffles.append(float(gamma_s))

        gamma_shuffles = np.array(gamma_shuffles)
        p_shuffle = float(np.mean(np.abs(gamma_shuffles) >= abs(gamma_hat)))

        # ---- Within-event weight-shuffle null ----
        # Permutes the posterior weights inside each event, destroying the
        # weight<->redshift pairing while preserving the candidate set's
        # marginal redshift structure. If gamma is unchanged under this
        # null, the channel is candidate-set-driven (catalog geometry)
        # rather than association-driven.
        gamma_wshuffles = []
        if posterior_key is not None and len(events) >= 3:
            wrng = np.random.default_rng(123)
            for _ in range(200):
                r_s, t_s, s_s = [], [], []
                for evt in events:
                    es = _event_stats(evt, wrng=wrng)
                    if es is None:
                        continue
                    r_s.append(es[1])
                    s_s.append(es[2])
                    t_s.append(es[3])
                r_s = np.asarray(r_s)
                t_s = np.asarray(t_s)
                W_s = 1.0 / np.asarray(s_s) ** 2
                sw = np.sum(W_s)
                swt = np.sum(W_s * t_s)
                swtt = np.sum(W_s * t_s * t_s)
                swr = np.sum(W_s * r_s)
                swtr = np.sum(W_s * r_s * t_s)
                det_s = sw * swtt - swt ** 2
                if abs(det_s) > 1e-20:
                    gamma_wshuffles.append(
                        float((sw * swtr - swt * swr) / det_s))
        gamma_wshuffles = np.array(gamma_wshuffles)
        if gamma_wshuffles.size:
            wshuffle_p = float(
                np.mean(np.abs(gamma_wshuffles) >= abs(gamma_hat)))
            wshuffle_median = float(np.median(gamma_wshuffles))
            wshuffle_std = float(np.std(gamma_wshuffles))
        else:
            wshuffle_p = None
            wshuffle_median = None
            wshuffle_std = None

        # ---- Canonical-contract injection (sensitivity + exclusion) ----
        # Signal-only injection through the measured pipeline response:
        # the canonical-true world predicts residuals r_eff = T_i * rc_i
        # + noise, where T_i is the channel's signal transmission — the
        # fraction of a distance-map distortion that survives into the
        # residual after the association step re-weights candidates toward
        # concordance (measured by step_02b: ~0.84 absorbed at the
        # canonical-contract-equivalent amplitude).  Cosmology-blind
        # events (GWOSC distance-inferred z) transmit exactly zero: their
        # catalog z re-derives under any true map, so their residuals are
        # ~0 under BOTH hypotheses.  Reports (a) the projected gamma,
        # (b) the recovered-gamma distribution, (c) the detection power
        # P(|Z_gamma| > 2 | canonical true), and (d) one-sided p-values of
        # the observed statistics under the canonical-injection
        # distribution — a calibrated significance, not an asymptotic one.
        # The optimistic T = 1 bound (no absorption) is also reported.
        N_INJ = 2000
        inj_rng = np.random.default_rng(2024)
        blind_arr = np.array(blind_list, dtype=bool)
        n_blind = int(blind_arr.sum())
        T_arr = np.where(blind_arr, 0.0, float(transmission))
        rc_eff = T_arr * rc_arr   # canonical prediction through pipeline

        # Transmitted-canonical chi2 on the observed data: the model the
        # pipeline would actually register under canonical-true.
        alpha_c_t = np.sum(W * (r_arr - rc_eff)) / sum_w
        chi2_canon_t = float(np.sum(W * (r_arr - alpha_c_t - rc_eff) ** 2))
        ln_bf_canon_t_vs_lcdm = -0.5 * (chi2_canon_t - chi2_gamma_0)

        noise = inj_rng.standard_normal((N_INJ, n)) * sigma_r_arr[None, :]
        resid_0 = None
        dchi2_i = None
        gam_i = None
        amp_excl = None
        if np.all(T_arr == 0.0):
            injection = {
                "status": "undefined_zero_transmission",
                "n_cosmology_blind_events": n_blind,
                "transmission": 0.0,
                "note": ("Every event in this channel is cosmology-blind: "
                         "the catalog redshift re-derives under any true "
                         "distance map, so the canonical contract predicts "
                         "the same residual (~0) as LCDM. The channel "
                         "carries no discriminating power by construction."),
            }
        else:
            gamma_canon_proj = (
                (sum_w * np.sum(W * rc_eff * t_arr)
                 - sum_wt * np.sum(W * rc_eff)) / det)
            # NOTE: Apple's Accelerate BLAS (arm64) leaves stale FP flags
            # set inside dgemv/dgemm, so these matmuls print spurious
            # divide/overflow warnings on macOS even with finite inputs.
            # Suppressed locally; nonfinite draws are instead counted
            # explicitly below so a genuine numerical failure cannot hide.
            with np.errstate(all="ignore"):
                r_inj = rc_eff[None, :] + noise               # (N_INJ, n)
                swr_i = r_inj @ W
                swtr_i = r_inj @ (W * t_arr)
                gam_i = (sum_w * swtr_i - sum_wt * swr_i) / det   # (N_INJ,)
                a_i = (r_inj - gam_i[:, None] * t_arr[None, :]) @ W / sum_w
                # chi2 under injected data for the three hypotheses
                resid_0 = r_inj - ((r_inj @ W) / sum_w)[:, None]
                chi2_0_i = np.sum(W[None, :] * resid_0 ** 2, axis=1)
                resid_c = (r_inj - rc_eff[None, :]
                           - ((r_inj - rc_eff[None, :]) @ W / sum_w)[:, None])
                chi2_c_i = np.sum(W[None, :] * resid_c ** 2, axis=1)
                dchi2_i = chi2_0_i - chi2_c_i   # >0 favors canonical
                # Optimistic no-absorption bound (T = 1 except blind)
                rc_opt = np.where(blind_arr, 0.0, rc_arr)
                gamma_proj_opt = (
                    (sum_w * np.sum(W * rc_opt * t_arr)
                     - sum_wt * np.sum(W * rc_opt)) / det)
                r_inj_o = rc_opt[None, :] + noise
                gam_o = ((sum_w * (r_inj_o @ (W * t_arr))
                          - sum_wt * (r_inj_o @ W)) / det)
            fin = np.isfinite(gam_i) & np.isfinite(dchi2_i)
            n_nonfinite = int((~fin).sum())
            gi_f, dc_f = gam_i[fin], dchi2_i[fin]
            fin_o = np.isfinite(gam_o)
            n_nonfinite += int((~fin_o).sum())
            go_f = gam_o[fin_o]
            sigma_g_i = math.sqrt(cov_gamma_gamma)
            power_z2 = (float(np.mean(np.abs(gi_f) / sigma_g_i > 2.0))
                        if gi_f.size else None)
            p_gamma_under_canon = (float(np.mean(gi_f <= gamma_hat))
                                   if gi_f.size else None)
            dchi2_obs_c = chi2_gamma_0 - chi2_canon_t
            p_dchi2_under_canon = (float(np.mean(dc_f <= dchi2_obs_c))
                                   if dc_f.size else None)
            power_z2_opt = (float(np.mean(np.abs(go_f) / sigma_g_i > 2.0))
                            if go_f.size else None)
            p_gamma_opt = (float(np.mean(go_f <= gamma_hat))
                           if go_f.size else None)
            # Amplitude exclusion: the injected signal is linear in the
            # amplitude a (r = a*rc + noise), so the projected gamma is
            # exactly a*gamma_canon_proj and the WLS sigma is amplitude-
            # independent.  The observed gamma therefore maps to an
            # a-measurement a_hat = gamma_obs/gamma* +/- sigma_a.
            amp_excl = None
            if abs(gamma_canon_proj) > 1e-12:
                a_hat = gamma_hat / gamma_canon_proj
                sigma_a = sigma_gamma / abs(gamma_canon_proj)
                a_upper_95 = a_hat + 1.645 * sigma_a
                a_upper_99 = a_hat + 2.326 * sigma_a
                from scipy.stats import norm as _norm
                excl_curve = {}
                for a_pt in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                    p_a = 1.0 - _norm.cdf(
                        gamma_hat, loc=a_pt * gamma_canon_proj,
                        scale=sigma_g_i)
                    excl_curve[f"a_{a_pt:g}"] = float(p_a)
                amp_excl = {
                    "convention": ("a multiplies the canonical contract: "
                                   "r_true = -a*ln(1+z); a=0 is GR, a=1 "
                                   "is Xi=1/(1+z)"),
                    "a_hat": float(a_hat),
                    "sigma_a": float(sigma_a),
                    "a_upper_95_cl_one_sided": float(a_upper_95),
                    "a_upper_99_cl_one_sided": float(a_upper_99),
                    "p_values_at_fixed_a": excl_curve,
                    "note": ("Exact under linearity of the weighted-least-"
                             "squares projection; biased channels read "
                             "a_hat conservative-high."),
                }
            injection = {
                "n_realizations": N_INJ,
                "n_cosmology_blind_events": n_blind,
                "transmission": float(transmission),
                "transmission_source": TRANSMISSION_SOURCE,
                "signal": ("r_sim = T_i * rc + N(0,sigma), rc = -ln(1+z) "
                           "(canonical Xi=1/(1+z)), T_i = channel "
                           "transmission (0 on cosmology-blind events)"),
                "calibration_scope": ("Conditional Gaussian residual simulation "
                                      "with a scalar mean transmission measured "
                                      "under a different finite-amplitude map; "
                                      "not a full end-to-end host reassociation, "
                                      "joint GW posterior, or selection-corrected "
                                      "canonical likelihood calibration."),
                "gamma_canonical_projected": float(gamma_canon_proj),
                "gamma_recovered_median": (float(np.median(gi_f))
                                          if gi_f.size else None),
                "gamma_recovered_std": (float(np.std(gi_f))
                                        if gi_f.size else None),
                "n_nonfinite_draws": n_nonfinite,
                "power_Z_gt_2": power_z2,
                "dchi2_canonical_median": (float(np.median(dc_f))
                                          if dc_f.size else None),
                "dchi2_canonical_q05": (float(np.percentile(dc_f, 5))
                                       if dc_f.size else None),
                "dchi2_canonical_q95": (float(np.percentile(dc_f, 95))
                                       if dc_f.size else None),
                "p_gamma_under_canonical": p_gamma_under_canon,
                "p_dchi2_under_canonical": p_dchi2_under_canon,
                "chi2_canonical_transmitted": chi2_canon_t,
                "ln_bf_canonical_transmitted_vs_lcdm": ln_bf_canon_t_vs_lcdm,
                "optimistic_T1_bound": {
                    "gamma_canonical_projected": float(gamma_proj_opt),
                    "power_Z_gt_2": power_z2_opt,
                    "p_gamma_under_canonical": p_gamma_opt,
                    "note": ("Assumes 100% signal transmission (no "
                             "association absorption) — an upper bound on "
                             "power and exclusion significance."),
                },
                "interpretation": (
                    "power_Z_gt_2 is the probability this channel would "
                    "detect the canonical contract at |Z|>2 if it were "
                    "true, after the measured association absorption. "
                    "p_gamma_under_canonical / p_dchi2_under_canonical are "
                    "the one-sided calibrated p-values of the observed "
                    "statistics under the canonical-injection "
                    "distribution; the optimistic T=1 bound shows the "
                    "best-case exclusion if the absorption measurement "
                    "overestimates the dilution. Valid only for channels "
                    "whose redshifts carry information independent of the "
                    "GW distance; on cosmology-blind channels (see "
                    "channel_note) these are diagnostic only."),
            }
        if amp_excl is not None:
            injection["amplitude_exclusion"] = amp_excl
        if channel_note and "COSMOLOGY-BLIND" in channel_note:
            injection["channel_caveat"] = channel_note

        # ---- Sign-excluded control fit (flip beta) ----
        def t_wrong(z_val):
            return float(math.log(tep_cosmo.phenomenological_redshift_factor(z_val, PHI_0, N_LAB, -BETA_LAB)))

        t_wrong_arr = np.array([t_wrong(z) for z in z_list], dtype=float)
        sum_wt_w = np.sum(W * t_wrong_arr)
        sum_wtt_w = np.sum(W * t_wrong_arr ** 2)
        sum_wtr_w = np.sum(W * t_wrong_arr * r_arr)
        det_w = sum_w * sum_wtt_w - sum_wt_w ** 2
        gamma_wrong = (sum_w * sum_wtr_w - sum_wt_w * sum_wr) / det_w if abs(det_w) > 1e-20 else 0.0
        chi2_wrong_fit = chi2_for_gamma(gamma_wrong)

        print_status(f"  [INFO] --- {label} ({n} events) ---", "INFO")
        print_status(f"  [INFO] H0_LCDM = {H0_lcdm:.2f}", "INFO")
        print_status(f"  [INFO] gamma_hat = {gamma_hat:+.4f} +/- {sigma_gamma:.4f}", "INFO")
        print_status(f"  [INFO] Z_gamma   = {Z_gamma:+.3f}", "INFO")
        print_status(f"  [INFO] chi2(gamma=0) = {chi2_gamma_0:.3f}", "INFO")
        print_status(f"  [INFO] chi2(gamma=1) = {chi2_gamma_1:.3f}", "INFO")
        print_status(f"  [INFO] chi2(canonical -ln(1+z)) = {chi2_canonical:.3f}", "INFO")
        print_status(f"  [INFO] ln BF(TEP vs LCDM) = {ln_bf_tep_vs_lcdm:+.3f}", "INFO")
        print_status(f"  [INFO] ln BF(canonical vs LCDM) = {ln_bf_canonical_vs_lcdm:+.3f}", "INFO")
        print_status(f"  [INFO] ln BF(TEP vs sign-excluded) = {ln_bf_tep_vs_wrong:+.3f}", "INFO")
        print_status(f"  [INFO] Spearman r={sp_corr:.3f}, p={sp_p:.4f}", "INFO")
        print_status(f"  [INFO] Shuffle p={p_shuffle:.4f}", "INFO")
        if wshuffle_p is not None:
            print_status(
                f"  [INFO] Weight-shuffle gamma med={wshuffle_median:+.2f} "
                f"p={wshuffle_p:.4f}", "INFO")
        if injection.get("status") == "undefined_zero_transmission":
            print_status(
                "  [INFO] Injection: undefined — zero canonical "
                "transmission (cosmology-blind channel)", "INFO")
        else:
            print_status(
                f"  [INFO] Injection (T={transmission:.2f}): "
                f"gamma*={gamma_canon_proj:+.1f} "
                f"rec={float(np.median(gi_f)):+.1f}"
                f"+/-{float(np.std(gi_f)):.1f} "
                f"power(Z>2)={power_z2:.2f} "
                f"p_obs={p_gamma_under_canon:.3f}", "INFO")

        return {
            "status": "ok",
            "n_events": n,
            "n_blind_events": n_blind,
            "channel_note": channel_note,
            "H0_lcdm": H0_lcdm,
            "alpha_hat": float(alpha_hat),
            "sigma_alpha": float(sigma_alpha),
            "gamma_hat": float(gamma_hat),
            "sigma_gamma": float(sigma_gamma),
            "Z_gamma": float(Z_gamma),
            "chi2_gamma_0": float(chi2_gamma_0),
            "chi2_gamma_1": float(chi2_gamma_1),
            "chi2_gamma_neg1": float(chi2_gamma_neg1),
            "chi2_gamma_free": float(chi2_gamma_free),
            "chi2_canonical_contract": float(chi2_canonical),
            "ln_bf_label_caveat": ("Legacy ln_bf_* keys contain -0.5 times "
                                   "profile chi2 differences, not Bayesian "
                                   "evidence ratios or marginalized Bayes factors."),
            "ln_bf_canonical_vs_lcdm": float(ln_bf_canonical_vs_lcdm),
            "chi2_wrong_fit": float(chi2_wrong_fit),
            "ln_bf_tep_vs_lcdm": float(ln_bf_tep_vs_lcdm),
            "ln_bf_tep_vs_wrong": float(ln_bf_tep_vs_wrong),
            "ln_bf_free_vs_lcdm": float(ln_bf_free_vs_lcdm),
            "spearman_r": float(sp_corr),
            "spearman_p": float(sp_p),
            "kendall_tau": float(kt_corr),
            "kendall_p": float(kt_p),
            "weighted_positive_fraction": float(weighted_positive),
            "shuffle_p_value": float(p_shuffle),
            "gamma_shuffled_median": float(np.median(gamma_shuffles)),
            "gamma_shuffled_std": float(np.std(gamma_shuffles)),
            "weight_shuffle_p": wshuffle_p,
            "weight_shuffle_gamma_median": wshuffle_median,
            "weight_shuffle_gamma_std": wshuffle_std,
            "n_weight_shuffles": int(gamma_wshuffles.size),
            "canonical_injection": injection,
            "event_names": event_names,
            "z_arr": z_list,
            "r_arr": [float(x) for x in r_arr],
            "t_arr": [float(x) for x in t_arr],
        }

    primary = compute_matched_filter(
        events_indep, "PRIMARY (independent-only)",
        channel_note=("host-catalog association redshifts (GLADE+ union "
                      "DESI DR1), distance-consistency-weighted posterior "
                      "marginalization"),
        transmission=T_POSTMEAN)
    # Bias controls: same events, redshift posterior marginalized under a
    # sky-probability-only association (no ΛCDM distance gate), and the
    # legacy point-redshift variant for regression comparison.
    primary_skyonly = compute_matched_filter(
        events_indep, "PRIMARY sky-only association control",
        posterior_key="redshift_posterior_sky",
        channel_note=("host-catalog association redshifts, sky-probability "
                      "weights only (no ΛCDM distance gate)"),
        transmission=1.0)   # sky weights carry no distance gate -> no absorption
    primary_pointz = compute_matched_filter(
        events_indep, "PRIMARY point-redshift legacy",
        posterior_key=None,
        channel_note="host-catalog effective point redshifts (legacy)",
        transmission=T_POINT)
    secondary = compute_matched_filter(
        events_all, "SECONDARY (full sample)",
        channel_note=("mixed sample: host-catalog association + GWOSC "
                      "distance-inferred redshifts; cosmological "
                      "information enters only through the catalog "
                      "subset"),
        transmission=T_POSTMEAN)
    fallback_control = compute_matched_filter(
        events_fallback, "FALLBACK-ONLY control",
        channel_note=(
            "GWOSC distance-inferred redshifts (dark_siren:GWOSC_no_skymap): "
            "residuals are ~0 by construction because the catalog z already "
            "satisfies d_L^LCDM(z)~d_GW under any true distance map. This "
            "channel is a null-construction control of pipeline machinery "
            "and is COSMOLOGY-BLIND: its injection power and "
            "p-values do not describe sensitivity to the canonical contract, "
            "since under any cosmology the observed residuals would remain "
            "~0."),
        transmission=0.0)

    # Evidence tier classification
    def evidence_tier(gamma_hat, sigma_gamma, Z_gamma, ln_bf, shuffle_p):
        if gamma_hat is None or sigma_gamma is None:
            return "insufficient_data"
        if gamma_hat > 0 and Z_gamma > 2.0 and ln_bf > math.log(10) and shuffle_p < 0.05:
            return "strong_evidence"
        if gamma_hat > 0 and Z_gamma > 2.0 and ln_bf > 0 and shuffle_p < 0.05:
            return "evidence"
        if gamma_hat > 0 and Z_gamma > 1.0:
            return "directional_hint"
        return "inconclusive"

    primary_tier = evidence_tier(
        primary.get("gamma_hat"),
        primary.get("sigma_gamma"),
        primary.get("Z_gamma"),
        primary.get("ln_bf_tep_vs_lcdm", -999),
        primary.get("shuffle_p_value", 1.0),
    )

    result = {
        "step": "07b",
        "title": "TEP Matched-Filter Statistic",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "locked_parameters": {"phi_0": PHI_0, "n": N_LAB, "beta": BETA_LAB},
        "primary_analysis": primary,
        "primary_skyonly_control": primary_skyonly,
        "primary_pointz_legacy": primary_pointz,
        "secondary_analysis": secondary,
        "fallback_control": fallback_control,
        "evidence_tier": primary_tier,
        "interpretation": {
            "gamma_equals_1": "Locked TEP predicts gamma = 1 (residuals follow ln A(z) template)",
            "gamma_equals_0": "LCDM predicts gamma = 0 (no redshift-dependent residual structure)",
            "gamma_equals_neg1": "Sign-excluded control predicts gamma = -1 (opposite residual structure)",
            "canonical_contract": (
                "The corpus's exact siren prediction is Xi(z) = 1/(1+z), residual "
                "r_c(z) = -ln(1+z); chi2_canonical_contract tests that point "
                "directly (ln_bf_canonical_vs_lcdm = -0.5*(chi2_canon - chi2_0))."
            ),
            "weight_shuffle_null": (
                "weight_shuffle permutes posterior weights within each event. "
                "A gamma that survives this null is candidate-set-driven "
                "(catalog geometry), not association-driven."
            ),
            "canonical_injection": (
                "canonical_injection simulates the canonical-true world "
                "through the measured pipeline response "
                "(r = T_i * -ln(1+z) + noise, T_i = channel transmission "
                "from the step_02b absorption measurement, 0 on "
                "cosmology-blind events). gamma_canonical_projected is "
                "the template gamma the contract predicts after "
                "absorption, power_Z_gt_2 the detection power, and "
                "p_gamma_under_canonical / p_dchi2_under_canonical the "
                "calibrated significance of the observed statistics. "
                "optimistic_T1_bound gives the no-absorption upper bound."
            ),
            "evidence_tiers": {
                "directional_hint": "gamma > 0 at >1 sigma",
                "evidence": "gamma > 0 at >2 sigma, positive BF, survives shuffle",
                "strong_evidence": "gamma > 0 at >2 sigma, BF > 10, survives shuffle",
            },
        },
        "note": (
            "This is the primary discovery statistic. It tests whether GW Hubble-diagram residuals "
            "carry the redshift-dependent mode ln A(z) predicted by locked TEP bi-metric propagation. "
            "Global H0 shifts are absorbed into the nuisance parameter alpha. "
            "The within-event weight-shuffle null quantifies how much of gamma is carried by the "
            "weight-redshift pairing versus the candidate set's marginal z structure; a gamma that "
            "persists under weight-shuffling is catalog-geometry-driven and must not be read as "
            "host-association evidence. The fallback_control channel uses GWOSC distance-inferred "
            "redshifts and is cosmology-blind by construction (residuals ~0 under any true distance "
            "map) — a pipeline-machinery null, not a cosmological constraint."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 07b] Complete. Evidence tier: {primary_tier}. Output written to {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_07b_tep_matched_filter", log_dir / "step_07b_tep_matched_filter.log")
    set_step_logger(logger)
    main()
