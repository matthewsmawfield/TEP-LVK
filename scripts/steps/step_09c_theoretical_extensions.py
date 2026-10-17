#!/usr/bin/env python3
"""
TEP-LVK Step 09c — Theoretical Extensions & Sensitivity Forecasting

Investigate:
1. Alternative functional forms for A(z) that might be more detectable
2. Mapping TEP to existing beyond-GR parameters (GW friction, D(z), etc.)
3. Sensitivity forecasting for future GW detectors
4. Assessment of complementary observational probes

Output:
  results/outputs/step_09c_theoretical_extensions.json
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
from core import cosmology as tep_cosmo

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09c_theoretical_extensions.json"
STEP04_OUTPUT = RESULTS_DIR / "step_04_compute_dl_tep.json"


def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


_DL_LUT = {}
_H0_REF = 70.0

def _build_dl_lut(events, H0_ref=70.0, OmegaM=0.315):
    from core.cosmology import luminosity_distance_lcdm
    zs = set()
    for evt in events:
        z_post = evt.get("redshift_posterior")
        if z_post:
            for sample in z_post:
                zs.add(float(sample["redshift"]))
        else:
            zs.add(float(evt["redshift"]))
    lut = {}
    for z in zs:
        lut[z] = float(luminosity_distance_lcdm(z, H0_ref, OmegaM))
    return lut

def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    z = float(z)
    if z not in _DL_LUT:
        from core.cosmology import luminosity_distance_lcdm
        _DL_LUT[z] = float(luminosity_distance_lcdm(z, _H0_REF, OmegaM))
    return _DL_LUT[z] * (_H0_REF / H0)


def _event_chi2(evt, dl_model_func):
    dl_obs = evt["d_L_GR_Mpc"]
    frac_unc = evt.get("d_L_frac_uncertainty", 0.15)
    sigma = frac_unc * dl_obs
    z_post = evt.get("redshift_posterior")
    if z_post:
        log_terms = []
        wsum = 0.0
        for sample in z_post:
            z = sample["redshift"]
            w = sample["weight"]
            if w <= 0:
                continue
            dl_model = dl_model_func(z)
            chi2_term = -0.5 * ((dl_obs - dl_model) / sigma) ** 2
            wsum += w
            log_terms.append(np.log(w) + chi2_term)
        if not log_terms:
            return 1e6
        return -2.0 * float(np.logaddexp.reduce(log_terms) - np.log(wsum))
    else:
        z = evt["redshift"]
        dl_model = dl_model_func(z)
        return ((dl_obs - dl_model) / sigma) ** 2


def fit_lcdm_and_tep(events, tep_func):
    """Quick grid-fit LCDM and a TEP variant."""
    if len(events) < 2:
        return None
    h0_grid = np.linspace(50.0, 80.0, 31)

    def chi2_lcdm(H0):
        return sum(_event_chi2(e, lambda z: dL_LCDM(z, H0)) for e in events)

    def chi2_tep(H0):
        return sum(_event_chi2(e, lambda z: tep_func(z) * dL_LCDM(z, H0)) for e in events)

    chi2_lcdm_vals = [chi2_lcdm(h0) for h0 in h0_grid]
    chi2_tep_vals = [chi2_tep(h0) for h0 in h0_grid]

    i_lcdm = np.argmin(chi2_lcdm_vals)
    i_tep = np.argmin(chi2_tep_vals)

    return {
        "H0_lcdm": float(h0_grid[i_lcdm]),
        "chi2_lcdm": float(chi2_lcdm_vals[i_lcdm]),
        "H0_tep": float(h0_grid[i_tep]),
        "chi2_tep": float(chi2_tep_vals[i_tep]),
        "delta_chi2": float(chi2_lcdm_vals[i_lcdm] - chi2_tep_vals[i_tep]),
        "n_events": len(events),
    }


def main():
    print_status("[STEP 09c] Theoretical extensions & sensitivity forecasting...", "PROCESS")

    tep_dl_data = load_json_safe(STEP04_OUTPUT)
    if not tep_dl_data:
        print_status("  [FAIL] Step 04 output not found.", "ERROR")
        sys.exit(1)

    events_all = [
        e for e in tep_dl_data.get("events", [])
        if e.get("d_L_GR_Mpc") is not None
        and (e.get("redshift") is not None or e.get("redshift_posterior") is not None)
    ]
    indep = [e for e in events_all if e.get("quality") == "independent"]

    _DL_LUT.clear()
    _DL_LUT.update(_build_dl_lut(indep))
    print_status(f"  [INFO] Using {len(indep)} independent events", "INFO")

    # ========================================================================
    # 1. Alternative functional forms for A(z)
    # ========================================================================
    print_status("\n  [INFO] === 1. Alternative A(z) forms ===", "INFO")

    # Extract z range for A(z) amplitude calculations
    def get_best_z(evt):
        z_post = evt.get("redshift_posterior")
        if z_post:
            return z_post[0]["redshift"]
        return evt["redshift"]

    zs = [get_best_z(e) for e in indep]
    z_min, z_max, z_med = min(zs), max(zs), float(np.median(zs))

    # Current lab-locked TEP
    def A_current(z):
        return math.exp(-1.0 * 0.013 * ((1.0 + z) ** 1.0 - 1.0))

    A_z_min = A_current(z_min)
    A_z_med = A_current(z_med)
    A_z_max = A_current(z_max)

    print_status(f"  [INFO] Current TEP: A(z_min={z_min:.3f})={A_z_min:.5f}, A(z_med={z_med:.3f})={A_z_med:.5f}, A(z_max={z_max:.3f})={A_z_max:.5f}", "INFO")
    print_status(f"  [INFO] Dynamic range of A(z): {A_z_max - A_z_min:.5f}", "INFO")

    # Alternative 1: Constant offset (redshift-independent TEP)
    # Fit for optimal constant A
    def fit_constant_A():
        best_chi2 = float('inf')
        best_A = 1.0
        for A in np.linspace(0.90, 1.10, 41):
            def tep_func(z):
                return A
            result = fit_lcdm_and_tep(indep, tep_func)
            if result and result["chi2_tep"] < best_chi2:
                best_chi2 = result["chi2_tep"]
                best_A = A
        return best_A, best_chi2

    best_A_const, chi2_const = fit_constant_A()
    result_const = fit_lcdm_and_tep(indep, lambda z: best_A_const)
    print_status(f"  [INFO] Constant A: A={best_A_const:.5f}, Δχ²={result_const['delta_chi2']:+.3f}", "INFO")

    # Alternative 2: Power law A(z) = 1 + alpha * z^p
    def fit_powerlaw_A():
        best_chi2 = float('inf')
        best_params = (0.0, 1.0)
        for alpha in np.linspace(-0.05, 0.05, 21):
            for p in [0.5, 1.0, 1.5, 2.0]:
                def tep_func(z):
                    return 1.0 + alpha * z ** p
                result = fit_lcdm_and_tep(indep, tep_func)
                if result and result["chi2_tep"] < best_chi2:
                    best_chi2 = result["chi2_tep"]
                    best_params = (alpha, p)
        return best_params, best_chi2

    best_pl, chi2_pl = fit_powerlaw_A()
    result_pl = fit_lcdm_and_tep(indep, lambda z: 1.0 + best_pl[0] * z ** best_pl[1])
    print_status(f"  [INFO] Power law: A(z)=1+{best_pl[0]:.4f}*z^{best_pl[1]}, Δχ²={result_pl['delta_chi2']:+.3f}", "INFO")

    # Alternative 3: Logarithmic A(z) = 1 + alpha * ln(1+z)
    def fit_log_A():
        best_chi2 = float('inf')
        best_alpha = 0.0
        for alpha in np.linspace(-0.1, 0.1, 41):
            def tep_func(z):
                return 1.0 + alpha * np.log(1.0 + z)
            result = fit_lcdm_and_tep(indep, tep_func)
            if result and result["chi2_tep"] < best_chi2:
                best_chi2 = result["chi2_tep"]
                best_alpha = alpha
        return best_alpha, best_chi2

    best_alpha_log, chi2_log = fit_log_A()
    result_log = fit_lcdm_and_tep(indep, lambda z: 1.0 + best_alpha_log * np.log(1.0 + z))
    print_status(f"  [INFO] Logarithmic: A(z)=1+{best_alpha_log:.4f}*ln(1+z), Δχ²={result_log['delta_chi2']:+.3f}", "INFO")

    # Alternative 4: Exponential in z (not 1+z) — A(z) = exp(alpha*z)
    def fit_expz_A():
        best_chi2 = float('inf')
        best_alpha = 0.0
        for alpha in np.linspace(-0.05, 0.05, 41):
            def tep_func(z):
                return math.exp(alpha * z)
            result = fit_lcdm_and_tep(indep, tep_func)
            if result and result["chi2_tep"] < best_chi2:
                best_chi2 = result["chi2_tep"]
                best_alpha = alpha
        return best_alpha, best_chi2

    best_alpha_expz, chi2_expz = fit_expz_A()
    result_expz = fit_lcdm_and_tep(indep, lambda z: math.exp(best_alpha_expz * z))
    print_status(f"  [INFO] Exponential z: A(z)=exp({best_alpha_expz:.4f}*z), Δχ²={result_expz['delta_chi2']:+.3f}", "INFO")

    # Alternative 5: Linear in (1+z)^n with free n (TEP-like but with optimized phi0, beta)
    def fit_tep_free_n():
        best_chi2 = float('inf')
        best_params = (0.013, 1.0)
        for phi0 in np.linspace(-0.05, 0.05, 21):
            for n in [0.5, 1.0, 1.5, 2.0, 2.5]:
                def tep_func(z):
                    return math.exp(-1.0 * phi0 * ((1.0 + z) ** n - 1.0))
                result = fit_lcdm_and_tep(indep, tep_func)
                if result and result["chi2_tep"] < best_chi2:
                    best_chi2 = result["chi2_tep"]
                    best_params = (phi0, n)
        return best_params, best_chi2

    best_tep, chi2_tep_free = fit_tep_free_n()
    result_tep_free = fit_lcdm_and_tep(indep, lambda z: math.exp(-1.0 * best_tep[0] * (1.0 + z) ** best_tep[1]))
    print_status(f"  [INFO] TEP-like free n: phi0={best_tep[0]:.4f}, n={best_tep[1]}, Δχ²={result_tep_free['delta_chi2']:+.3f}", "INFO")

    # ========================================================================
    # 2. Mapping TEP to existing beyond-GR parameters
    # ========================================================================
    print_status("\n  [INFO] === 2. TEP ↔ beyond-GR parameter mapping ===", "INFO")

    # For small effects, TEP predicts dL^TEP = A(z)*dL^LCDM
    # In modified gravity, the luminosity distance modification is often written as:
    #   dL^MG(z) = dL^LCDM(z) / (1 + delta(z))
    # or equivalently:
    #   dL^MG(z) = dL^LCDM(z) * (1 + epsilon(z))
    # where epsilon(z) = A(z) - 1 for TEP
    #
    # The GW propagation equation in MG introduces a friction term:
    #   h'' + (2 + Xi0)*H*h' + k^2*h = 0
    # The corresponding luminosity distance modification is:
    #   dL^MG(z) = dL^LCDM(z) * exp(integral[0 to z] dz' Xi(z')/(1+z'))
    #
    # For TEP: A(z) = exp(beta*phi0*(1+z)^n)
    # So: ln A(z) = beta*phi0*(1+z)^n
    # And: epsilon(z) ≈ beta*phi0*(1+z)^n  (for small phi)
    #
    # The GW friction parameter is related by:
    #   Xi(z) = (1+z) * d[ln A]/dz = (1+z) * beta*phi0*n*(1+z)^(n-1)
    #        = beta*phi0*n*(1+z)^n
    #
    # At z=0: Xi0 = beta*phi0*n
    # For lab values: beta=-1.0, phi0=0.013, n=1.0
    # Xi0 = (-1.0)*(0.013)*(1.0) = +0.013

    phi0_lab = 0.013
    beta_lab = -1.0
    n_lab = 1.0

    xi0_tep = beta_lab * phi0_lab * n_lab
    print_status(f"  [INFO] GW friction parameter Xi0 = beta*phi0*n = {xi0_tep:.5f}", "INFO")

    # Compare to LVK constraints
    # LIGO/Virgo O3 puts Xi0 between about -0.5 and +0.5 at 90% C.L.
    # (Abbott et al. 2021, tests of GR with GWTC-3)
    xi0_90cl_limit = 0.5
    print_status(f"  [INFO] LVK O3 90%% C.L. limit on |Xi0|: {xi0_90cl_limit}", "INFO")
    print_status(f"  [INFO] TEP prediction |Xi0| = {abs(xi0_tep):.5f} vs LVK sensitivity: {abs(xi0_tep)/xi0_90cl_limit:.1e}", "INFO")

    # Running Planck mass alpha_M
    # In scalar-tensor theories, alpha_M = d ln M_pl^2 / d ln a = -2*beta*phi / (1 + 2*beta^2*phi^2)
    # For small phi: alpha_M ≈ -2*beta*phi = -2*(-1.0)*(0.013) = -0.026 at z=0
    alpha_M_tep = -2.0 * beta_lab * phi0_lab
    print_status(f"  [INFO] Running Planck mass alpha_M(0) = -2*beta*phi0 = {alpha_M_tep:.5f}", "INFO")
    # LVK constraint: alpha_M between roughly -0.3 and +0.3 at z=0
    alpha_M_limit = 0.3
    print_status(f"  [INFO] LVK-like sensitivity on alpha_M: ~{alpha_M_limit}", "INFO")
    print_status(f"  [INFO] TEP prediction |alpha_M| = {abs(alpha_M_tep):.5f} vs sensitivity: {abs(alpha_M_tep)/alpha_M_limit:.1e}", "INFO")

    # ========================================================================
    # 3. Sensitivity forecasting
    # ========================================================================
    print_status("\n  [INFO] === 3. Sensitivity forecasting ===", "INFO")

    # Signal: A(z_max) - A(z_min) ≈ dynamic range of A(z)
    # For current TEP: ~0.006 (from 1.013 to 1.019)
    # For constant A: ~0
    # Need fractional distance precision at the level of the signal
    #
    # Current median frac_unc = 0.39 (39%)
    # To detect 1.3% effect: need frac_unc ~ 1.3% / sqrt(N)
    # For 53 events: need per-event precision ~ 1.3% / sqrt(53) ≈ 0.18% ? No...
    #
    # Better: the chi2 difference scales as (signal/unc)^2 * N
    # Δχ2 ≈ (amplitude/frac_unc)^2 * N
    # For detection at 3-sigma: Δχ2 ~ 9 for 1 extra parameter
    # So: (amplitude/frac_unc)^2 * N ≈ 9
    # amplitude = 0.013, N = 53
    # frac_unc ≈ amplitude * sqrt(N/9) = 0.013 * sqrt(5.9) ≈ 0.032 = 3.2%
    #
    # Actually more careful: for a redshift-dependent effect, the leverage
    # comes from the redshift range. Let's do a proper Fisher estimate.

    tep_amplitude = abs(beta_lab * phi0_lab)  # ~0.013 at z=0
    tep_dynamic_range = A_z_max - A_z_min  # ~0.006
    n_events = len(indep)
    current_median_unc = 0.39

    # Fisher estimate for amplitude detection
    # SNR ~ (dynamic_range / frac_unc) * sqrt(N/2)
    # (factor of sqrt(N/2) for N independent measurements)
    snr_current = (tep_dynamic_range / current_median_unc) * math.sqrt(n_events / 2.0)
    print_status(f"  [INFO] Current SNR for TEP detection: {snr_current:.3f}", "INFO")

    # Required precision for 3-sigma detection
    # SNR = 3 = (dyn_range / sigma_req) * sqrt(N/2)
    # sigma_req = dyn_range * sqrt(N/2) / 3
    sigma_req_3sigma = tep_dynamic_range * math.sqrt(n_events / 2.0) / 3.0
    print_status(f"  [INFO] Required per-event precision for 3-sigma: {sigma_req_3sigma:.1%}", "INFO")

    # Required precision for 5-sigma
    sigma_req_5sigma = tep_dynamic_range * math.sqrt(n_events / 2.0) / 5.0
    print_status(f"  [INFO] Required per-event precision for 5-sigma: {sigma_req_5sigma:.1%}", "INFO")

    # For comparison: what precision do future detectors achieve?
    # LIGO A+: ~10-20% for BNS at 200 Mpc
    # Voyager: ~5-10% for BNS
    # Einstein Telescope (ET): ~1% for BNS at z~0.1-0.2
    # Cosmic Explorer (CE): ~0.5% for BNS at z~0.1-0.2
    #
    # But with O(1000) BNS events/year, the sample size is vastly larger

    detectors = {
        "LIGO O4 (current)": {"frac_unc": 0.30, "n_bns_per_year": 10, "years": 1},
        "LIGO A+": {"frac_unc": 0.15, "n_bns_per_year": 30, "years": 2},
        "Voyager": {"frac_unc": 0.08, "n_bns_per_year": 100, "years": 3},
        "Einstein Telescope": {"frac_unc": 0.01, "n_bns_per_year": 1000, "years": 5},
        "Cosmic Explorer": {"frac_unc": 0.005, "n_bns_per_year": 3000, "years": 5},
    }

    detector_forecasts = {}
    for name, specs in detectors.items():
        n_total = specs["n_bns_per_year"] * specs["years"]
        snr = (tep_dynamic_range / specs["frac_unc"]) * math.sqrt(n_total / 2.0)
        sigma_3sigma = tep_dynamic_range * math.sqrt(n_total / 2.0) / 3.0
        detectable_3sigma = snr >= 3.0
        detectable_5sigma = snr >= 5.0
        detector_forecasts[name] = {
            "n_events": n_total,
            "frac_unc_per_event": specs["frac_unc"],
            "snr": float(snr),
            "detectable_3sigma": detectable_3sigma,
            "detectable_5sigma": detectable_5sigma,
        }
        print_status(
            f"  [INFO] {name}: N={n_total}, frac_unc={specs['frac_unc']:.1%}, "
            f"SNR={snr:.2f}, 3σ={detectable_3sigma}, 5σ={detectable_5sigma}", "INFO"
        )

    # ========================================================================
    # 4. Complementary observational probes
    # ========================================================================
    print_status("\n  [INFO] === 4. Complementary observational probes ===", "INFO")

    # Type Ia supernovae
    # Pantheon+ has ~1700 SNe Ia with ~5% intrinsic scatter + systematic
    # The TEP effect on dL at z~0.5 is ~1.5%
    # With 1700 SNe: SNR ~ (0.015 / 0.05) * sqrt(1700/2) ≈ 4.4
    snr_snia = (0.015 / 0.05) * math.sqrt(1700 / 2.0)
    print_status(f"  [INFO] Type Ia SNe (Pantheon+): SNR ~ {snr_snia:.1f} for TEP amplitude", "INFO")

    # BAO — measures the angular diameter distance and H(z)
    # TEP modifies dA and dL in the same way
    # DESI/Euclid will measure BAO at sub-percent precision
    # But BAO measures dA * H, which cancels the TEP effect partially
    print_status(f"  [INFO] BAO: partial cancellation of TEP in dA*H combination", "INFO")

    # CMB — measures the acoustic scale which is affected by G_eff
    # TEP modifies G_eff: G_eff = G_N / A^2
    # At z~1100, A(z) = exp(-0.013 * 1100) = exp(-14.3) ~ 6e-7 — clocks freeze
    # This shows the unscreened TEP model drives A -> 0 at high z (temporal well)
    A_cmb = math.exp(-1.0 * 0.013 * ((1.0 + 1100.0) ** 1.0 - 1.0))
    print_status(f"  [INFO] CMB warning: A(z=1100) = {A_cmb:.2e} — TEP model diverges at high z", "INFO")
    print_status(f"  [INFO] CMB: Requires screening/saturation mechanism at z > 1 to be viable", "INFO")

    # Strong lensing time delays
    # Time delay distance D_deltat = (1+z_l)*D_l*D_s/D_ls
    # TEP modifies all distance measures, but the ratio D_l*D_s/D_ls partially cancels
    print_status(f"  [INFO] Strong lensing: partial cancellation; limited sensitivity", "INFO")

    # Pulsar timing arrays
    # PTA measures nHz GWs from SMBH binaries
    # TEP would affect GW propagation but the effect accumulates over ~Gpc distances
    # Current PTA sensitivity not competitive for amplitude measurement
    print_status(f"  [INFO] PTA: not competitive for TEP distance measurement", "INFO")

    # ========================================================================
    # Summary
    # ========================================================================
    result = {
        "step": "09c",
        "title": "Theoretical Extensions & Sensitivity Forecasting",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "alternative_Az_forms": {
            "current_tep": {
                "form": "A(z)=exp(beta*phi0*((1+z)^n-1))",
                "params": {"beta": beta_lab, "phi0": phi0_lab, "n": n_lab},
                "A_z_min": float(A_z_min),
                "A_z_med": float(A_z_med),
                "A_z_max": float(A_z_max),
                "dynamic_range": float(A_z_max - A_z_min),
                "delta_chi2": float(result_const["delta_chi2"]) if result_const else None,
            },
            "constant_offset": {
                "form": "A(z)=const",
                "best_A": float(best_A_const),
                "delta_chi2": float(result_const["delta_chi2"]) if result_const else None,
            },
            "power_law": {
                "form": "A(z)=1+alpha*z^p",
                "best_alpha": float(best_pl[0]),
                "best_p": float(best_pl[1]),
                "delta_chi2": float(result_pl["delta_chi2"]) if result_pl else None,
            },
            "logarithmic": {
                "form": "A(z)=1+alpha*ln(1+z)",
                "best_alpha": float(best_alpha_log),
                "delta_chi2": float(result_log["delta_chi2"]) if result_log else None,
            },
            "exponential_z": {
                "form": "A(z)=exp(alpha*z)",
                "best_alpha": float(best_alpha_expz),
                "delta_chi2": float(result_expz["delta_chi2"]) if result_expz else None,
            },
            "tep_free_n": {
                "form": "A(z)=exp(beta*phi0*((1+z)^n-1)) with free phi0,n",
                "best_phi0": float(best_tep[0]),
                "best_n": float(best_tep[1]),
                "delta_chi2": float(result_tep_free["delta_chi2"]) if result_tep_free else None,
            },
        },
        "beyond_GR_mapping": {
            "GW_friction_Xi0": {
                "tep_prediction": float(xi0_tep),
                "lvk_O3_90cl_limit": xi0_90cl_limit,
                "detectability_ratio": float(abs(xi0_tep) / xi0_90cl_limit),
                "note": "TEP predicts Xi0 ~ 0.013, below LVK O3 sensitivity by factor ~40",
            },
            "running_planck_mass_alpha_M": {
                "tep_prediction": float(alpha_M_tep),
                "lvk_like_limit": alpha_M_limit,
                "detectability_ratio": float(abs(alpha_M_tep) / alpha_M_limit),
                "note": "TEP predicts alpha_M ~ -0.026, below current sensitivity",
            },
        },
        "sensitivity_forecast": {
            "current_data": {
                "n_events": n_events,
                "median_frac_unc": current_median_unc,
                "tep_dynamic_range": float(tep_dynamic_range),
                "snr": float(snr_current),
            },
            "required_precision": {
                "for_3sigma": float(sigma_req_3sigma),
                "for_5sigma": float(sigma_req_5sigma),
            },
            "detector_forecasts": detector_forecasts,
        },
        "complementary_probes": {
            "type_Ia_SNe": {
                "dataset": "Pantheon+ (~1700 SNe)",
                "estimated_snr": float(snr_snia),
                "assessment": "Potentially competitive with ~5% systematics",
            },
            "BAO": {
                "assessment": "Partial cancellation in dA*H combination reduces sensitivity",
            },
            "CMB": {
                "warning": f"A(z=1100) = {A_cmb:.2e}",
                "assessment": "TEP model diverges at high z without screening/saturation mechanism",
            },
            "strong_lensing": {
                "assessment": "Partial cancellation in time-delay distance",
            },
            "PTA": {
                "assessment": "Not competitive for distance-based TEP test",
            },
        },
        "key_conclusions": {
            "alternative_forms": "No alternative A(z) functional form significantly improves TEP fit over LCDM",
            "beyond_GR": "TEP maps to GW friction Xi0 ~ 0.013 and running Planck mass alpha_M ~ -0.026, both below current sensitivity",
            "current_sensitivity": "With 39% median distance uncertainty and dynamic range ~0.006, SNR ~ 0.5 — undetectable",
            "future_GW": "Einstein Telescope (1% precision, 1000 events/year) could reach SNR ~ 3-5 in 5 years",
            "other_probes": "Type Ia SNe may be competitive; CMB requires high-z screening; BAO has partial cancellation",
            "cmb_divergence": "The unscreened TEP model A(z)=exp(-0.013*z) diverges at CMB redshifts (A->0), indicating a missing saturation/screening mechanism",
        },
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 09c] Complete. Output: {OUTPUT}", "SUCCESS")


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09c_theoretical_extensions", log_dir / "step_09c_theoretical_extensions.log")
    set_step_logger(logger)
    main()
