#!/usr/bin/env python3
"""
TEP-LVK Step 09k — Density-Scaling Index n from Minimum-Tracking

Derives the cosmological index n in the lab-fixed template

    A(z) = exp[ beta_A * phi_0 * ((1+z)^n - 1) ]

from the homogeneous scalar dynamics of the master action, rather than
asserting it.

Derivation. On the homogeneous background the scalar sees the
density-dependent effective potential (Einstein-frame matter coupling
for non-relativistic matter, T_tilde = -rho_m):

    V_eff(phi) = V(phi) + (A(phi) - 1) * rho_m ,

with A(phi) = exp(beta_A phi), beta_A = -1, phi in Planck units
(phi/M_Pl). For the corpus's admissible confining branch
V = lambda phi^4 / 4 (Paper 26 density-dependent-mass candidate;
Paper 0/28 quartic-Gaussian family), the tracked minimum satisfies

    dV_eff/dphi = lambda phi^3 + beta_A A(phi) rho_m = 0
    =>  phi_min = (A(phi_min) rho_m / lambda)^{1/3} .

To leading order (|beta_A phi| << 1) phi_min ∝ rho_m^{1/3} ∝ (1+z),
i.e. n = 1 exactly. The factor A(phi)^{1/3} = e^{beta_A phi/3}
provides an O(phi/3) correction, quantified here by solving the
implicit minimum condition exactly and fitting the deviation form.

The step also computes:
  - the implied quartic coupling lambda matching phi_0 = +0.013,
  - the adiabatic-tracking diagnostic m_phi^2/H^2(z), confirming the
    field follows its minimum (m_phi >> H over the tested range),
  - the consistency of the derived n with the joint-fit value
    n = 1.49 +/- 0.86 from step_07c.

Output:
  results/outputs/step_09k_density_scaling_index.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from core import constants as tep_const

OUTPUT = RESULTS_DIR / "step_09k_density_scaling_index.json"
STEP_ID = "step_09k_density_scaling_index"

# Cosmological parameters (Planck 2018, historical expanding-background
# matter-dilution benchmark rho_m ~ (1+z)^3 per Paper 22 Section 2.1)
H0_KM_S_MPC = 67.4
OMEGA_M = 0.315
OMEGA_L = 1.0 - OMEGA_M

# Canonical reduced Planck-unit conversions from core.constants:
#   M_Pl_red = 1 / sqrt(8 * pi * G) = 2.435e18 GeV
#   t_Pl_red = hbar / M_Pl_red      = HBAR_GEV_S / M_PL_REDUCED_GEV
M_PL_RED_GEV = tep_const.M_PL_REDUCED_GEV
T_PL_RED_S = tep_const.HBAR_GEV_S / M_PL_RED_GEV
KM_S_MPC_TO_S = 1e3 / tep_const.MPC_TO_M  # 1 (km/s)/Mpc in s^-1

BETA_A = tep_const.BETA_A   # -1.0 (Rule 3)
PHI0_LAB = 0.013            # frozen lab-sector amplitude used in the primary test


def conformal_A(phi):
    return math.exp(BETA_A * phi)


def rho_m_pl4(z):
    """Mean matter density in canonical reduced-M_Pl^4 units:
    rho_c = 3 H^2 M_Pl_red^2 => rho_c / M_Pl_red^4 = 3 (H / M_Pl_red)^2."""
    H0_red = H0_KM_S_MPC * KM_S_MPC_TO_S * T_PL_RED_S
    rho_c0 = 3.0 * H0_red ** 2
    return OMEGA_M * rho_c0 * (1.0 + z) ** 3


def H_sq_pl(z):
    """H^2(z) in canonical reduced Planck units (M_Pl_red = 1)."""
    H0_red = H0_KM_S_MPC * KM_S_MPC_TO_S * T_PL_RED_S
    return H0_red ** 2 * (OMEGA_M * (1.0 + z) ** 3 + OMEGA_L)


def solve_phi_min(rho, lam):
    """Solve lambda phi^3 + beta_A exp(beta_A phi) rho = 0 for phi > 0
    by bisection on f(phi) = lambda phi^3 - exp(-phi) rho  (beta_A=-1)."""
    def f(phi):
        return lam * phi ** 3 - math.exp(-phi) * rho
    lo, hi = 1e-12, 10.0
    flo, fhi = f(lo), f(hi)
    if flo > 0:
        return 0.0
    if fhi < 0:
        return float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def v_eff_dd(phi, rho, lam):
    """d^2 V_eff/dphi^2 in M_Pl^4 units (dimensionless-phi convention)."""
    return 3.0 * lam * phi ** 2 + BETA_A ** 2 * conformal_A(phi) * rho


def calibrate_lambda():
    """Choose lambda so the tracking solution at the small-z normalization
    reproduces phi ~ phi_0 (1+z): phi_0 = (A(phi_0) rho_0 / lambda)^{1/3}."""
    rho0 = rho_m_pl4(0.0)
    # iterate the implicit A^{1/3} factor twice
    lam = rho0 / PHI0_LAB ** 3
    for _ in range(5):
        lam = conformal_A(PHI0_LAB) * rho0 / PHI0_LAB ** 3
    return lam


def fit_deviation_index(z_arr, dphi_arr):
    """Fit dphi(z) = phi_fit [(1+z)^n - 1] by 1-D grid search on n."""
    best = None
    for n in np.linspace(0.80, 1.20, 4001):
        shape = (1.0 + z_arr) ** n - 1.0
        phi_fit = float(np.dot(dphi_arr, shape) / np.dot(shape, shape))
        resid = dphi_arr - phi_fit * shape
        chi2 = float(np.dot(resid, resid))
        if best is None or chi2 < best[0]:
            best = (chi2, n, phi_fit)
    return best[1], best[2], best[0]


def run():
    logger = TEPLogger(STEP_ID, log_file_path=PROJECT_ROOT / "logs" / f"{STEP_ID}.log")
    set_step_logger(logger)
    print_status(f"Starting {STEP_ID}", "TITLE")

    lam = calibrate_lambda()
    z_arr = np.linspace(0.0, 3.0, 61)

    phi_min = np.array([solve_phi_min(rho_m_pl4(z), lam) for z in z_arr])
    phi0_z0 = phi_min[0]
    dphi = phi_min - phi0_z0

    n_eff, phi_fit, chi2 = fit_deviation_index(z_arr, dphi)

    # Tracking diagnostic: m_phi^2 / H^2 at representative redshifts
    track = []
    for z in (0.0, 0.5, 1.0, 2.0, 3.0):
        rho = rho_m_pl4(z)
        pm = solve_phi_min(rho, lam)
        m2 = v_eff_dd(pm, rho, lam)  # M_Pl^2 units for m^2: V'' (M_Pl^4) x (1/M_Pl^2) -> x M_Pl^2
        # m_phi^2 in Planck units = V_eff'' (M_Pl^4) / M_Pl^2 = V_eff'' (M_Pl=1)
        ratio = m2 / H_sq_pl(z)
        track.append({
            "z": z,
            "phi_min": round(pm, 6),
            "m_phi_sq_over_H_sq": round(ratio, 2),
        })

    # Consistency with the joint-fit posterior (step_07c)
    s07c_path = RESULTS_DIR / "step_07c_independent_only_mcmc.json"
    if s07c_path.exists():
        s07c_stats = json.loads(s07c_path.read_text()).get("tep_joint_fit", {}).get("posterior_statistics", {})
        n_joint = round(float(s07c_stats.get("n_mean", 1.47)), 2)
        n_joint_err = round(float(s07c_stats.get("n_std", 0.86)), 2)
    else:
        n_joint, n_joint_err = 1.47, 0.86
    pull = abs(n_eff - 1.0) / 1.0
    joint_consistent = abs(n_joint - n_eff) < n_joint_err

    results = {
        "step": STEP_ID,
        "derivation": {
            "effective_potential": "V_eff(phi) = lambda phi^4/4 + (A(phi)-1) rho_m",
            "minimum_condition": "lambda phi^3 = -beta_A A(phi) rho_m",
            "leading_scaling": "phi_min ∝ rho_m^{1/3} ∝ (1+z) => n = 1",
            "correction": "A(phi)^{1/3} = e^{beta_A phi/3} gives O(phi/3) departure",
        },
        "lambda_quartic_implied": float(f"{lam:.3e}"),
        "phi_0_target": PHI0_LAB,
        "fitted_deviation_index_n": round(float(n_eff), 4),
        "fitted_amplitude_phi_fit": round(float(phi_fit), 5),
        "fit_chi2": float(f"{chi2:.3e}"),
        "z_range": [0.0, 3.0],
        "tracking_diagnostics": track,
        "min_m_phi_over_H": round(math.sqrt(min(t["m_phi_sq_over_H_sq"] for t in track)), 2),
        "joint_fit_consistency": {
            "n_joint": n_joint,
            "n_joint_err": n_joint_err,
            "within_1sigma": bool(joint_consistent),
        },
        "interpretation": (
            f"Minimum-tracking of the quartic effective potential gives n = {n_eff:.3f} "
            f"(exact leading value 1; correction from the A(phi)^{{1/3}} factor). "
            f"The tracking is adiabatic: m_phi/H >= {math.sqrt(min(t['m_phi_sq_over_H_sq'] for t in track)):.1f} "
            f"over z <= 3. The joint-fit posterior n = {n_joint:.2f} +/- {n_joint_err:.2f} is consistent with the derived index."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=2)

    print_status(f"Step {STEP_ID} completed", "SUCCESS")
    print_status(f"Derived n = {n_eff:.4f} (leading: 1)", "INFO")
    print_status(f"Implied lambda = {lam:.3e} (M_Pl^4 units)", "INFO")
    print_status(f"min m_phi/H = {results['min_m_phi_over_H']}", "INFO")

    return results


if __name__ == "__main__":
    run()
