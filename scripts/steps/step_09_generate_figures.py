#!/usr/bin/env python3
"""
TEP-LVK Step 09 — Generate Figures

Generate all manuscript figures from verified pipeline outputs.
All plotted values must originate from real analysis steps;
no hand-tuned or synthetic values are permitted.
"""

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from core import constants as tep_const

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09_generate_figures.json"

def load_json_safe(filepath):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)

def dL_LCDM(z, H0, OmegaM=0.315, OmegaL=0.685):
    from scipy.integrate import quad
    def E_inv(zp):
        return 1.0 / math.sqrt(OmegaM * (1 + zp)**3 + OmegaL)
    integral, _ = quad(E_inv, 0, z)
    c_over_H0 = 299792.458 / H0
    return c_over_H0 * (1 + z) * integral

def main():
    print_status("[STEP 09] Generating manuscript figures...", "PROCESS")

    figures = []

    # ====================================================================
    # FIGURE 1: Hubble Diagram — data + ΛCDM + TEP curves
    # ====================================================================
    step04 = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")
    step06 = load_json_safe(RESULTS_DIR / "step_06_h0_reconciliation.json")

    if step04 and step06:
        fig, ax = plt.subplots(figsize=(8, 6))
        events = [e for e in step04.get("events", [])
                if e.get("d_L_GR_Mpc") is not None and e.get("redshift") is not None]

        z_data = [e["redshift"] for e in events]
        dl_data = [e["d_L_GR_Mpc"] for e in events]
        dl_tep = [e.get("d_L_TEP_Mpc") for e in events]

        # Data points
        ax.scatter(z_data, dl_data, s=40, color="#2E86AB", alpha=0.7, edgecolors="black", zorder=5, label="Combined GWTC (GR d_L)")

        # Model curves
        H0_lcdm = step06["lcdm_fit"]["best_fit_h0"]
        H0_tep = step06["tep_lab_fixed_fit"]["best_fit_h0"]
        phi0 = step06["tep_lab_fixed_fit"]["fixed_parameters"]["phi_0"]
        n = step06["tep_lab_fixed_fit"]["fixed_parameters"]["n"]
        beta = step06["tep_lab_fixed_fit"]["fixed_parameters"]["beta"]

        z_smooth = np.linspace(0.01, max(z_data) * 1.2, 200)
        dl_lcdm_curve = [dL_LCDM(z, H0_lcdm) for z in z_smooth]
        dl_tep_curve = []
        for z in z_smooth:
            dl_lcdm_z = dL_LCDM(z, H0_tep)
            phi_z = phi0 * (1 + z)**n
            a_z = math.exp(beta * phi_z)
            dl_tep_curve.append(a_z * dl_lcdm_z)

        ax.plot(z_smooth, dl_lcdm_curve, "k--", lw=2, label=f"ΛCDM (H0={H0_lcdm:.1f})")
        ax.plot(z_smooth, dl_tep_curve, "r-", lw=2, label=f"TEP (H0={H0_tep:.1f})")

        ax.set_xlabel("Redshift $z$")
        ax.set_ylabel("Luminosity distance $d_L$ (Mpc)")
        ax.set_title("Hubble Diagram: Combined GWTC Standard Sirens")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fpath = FIGURES_DIR / "fig_01_hubble_diagram.png"
        fig.savefig(fpath, dpi=200)
        plt.close(fig)
        figures.append({"figure_number": 1, "title": "Hubble Diagram", "file": str(fpath), "status": "PLOTTED"})
        print_status(f"  [FIG 1] Hubble diagram plotted -> {fpath.name}", "SUCCESS")

    # ====================================================================
    # FIGURE 2: H0 comparison bar chart
    # ====================================================================
    if step06:
        fig, ax = plt.subplots(figsize=(7, 5))
        models = ["ΛCDM", "TEP\n(lab-fixed)", "TEP\n(joint-fit)", "Planck", "SH0ES"]
        h0s = [
            step06["lcdm_fit"]["best_fit_h0"],
            step06["tep_lab_fixed_fit"]["best_fit_h0"],
            step06["tep_joint_fit"]["best_fit_h0"],
            step06["reference_values"]["planck_cmb"]["h0_km_s_mpc"],
            step06["reference_values"]["sh0es_local"]["h0_km_s_mpc"],
        ]
        bar_colors = ["#2E86AB", "#A23B72", "#F18F01", "#8B8B8B", "#8B8B8B"]
        bars = ax.bar(models, h0s, color=bar_colors, alpha=0.85, edgecolor="black")
        ax.set_ylabel("$H_0$ (km/s/Mpc)")
        ax.set_title("Best-fit $H_0$ Comparison")
        ax.set_ylim(60, 80)
        for bar, val in zip(bars, h0s):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        fig.tight_layout()
        fpath = FIGURES_DIR / "fig_02_h0_reconciliation.png"
        fig.savefig(fpath, dpi=200)
        plt.close(fig)
        figures.append({"figure_number": 2, "title": "H0 Comparison", "file": str(fpath), "status": "PLOTTED"})
        print_status(f"  [FIG 2] H0 comparison plotted -> {fpath.name}", "SUCCESS")

    # ====================================================================
    # FIGURE 3: Model comparison — Δchi2 and ΔBIC
    # ====================================================================
    step07 = load_json_safe(RESULTS_DIR / "step_07_statistical_tests.json")
    if step07:
        fig, ax = plt.subplots(figsize=(7, 5))
        labels_comp = ["Δchi2\n(lab-fixed)", "ΔBIC\n(lab-fixed)", "Δchi2\n(joint)", "ΔBIC\n(joint)"]
        vals = [
            step07["model_comparison"]["delta_chi2_lab_fixed"],
            step07["model_comparison"]["delta_bic_lab_fixed"],
            step07["model_comparison"]["delta_chi2_joint"],
            step07["model_comparison"]["delta_bic_joint"],
        ]
        colors_comp = ["#2E86AB", "#2E86AB", "#A23B72", "#A23B72"]
        bars = ax.bar(labels_comp, vals, color=colors_comp, alpha=0.85, edgecolor="black")
        ax.axhline(0, color="black", lw=0.5)
        ax.axhline(2, color="green", ls="--", lw=1, alpha=0.5, label="Positive evidence")
        ax.axhline(-2, color="green", ls="--", lw=1, alpha=0.5)
        ax.axhline(6, color="orange", ls="--", lw=1, alpha=0.5, label="Strong evidence")
        ax.axhline(-6, color="orange", ls="--", lw=1, alpha=0.5)
        ax.set_ylabel("Δ (ΛCDM − TEP)")
        ax.set_title("Model Comparison: ΛCDM vs. TEP")
        ax.legend(loc="upper right", fontsize=8)
        for bar, val in zip(bars, vals):
            offset = 0.3 if val >= 0 else -0.5
            ax.text(bar.get_x() + bar.get_width()/2, val + offset,
                    f"{val:.2f}", ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=9, fontweight="bold")
        fig.tight_layout()
        fpath = FIGURES_DIR / "fig_03_model_comparison.png"
        fig.savefig(fpath, dpi=200)
        plt.close(fig)
        figures.append({"figure_number": 3, "title": "Model Comparison", "file": str(fpath), "status": "PLOTTED"})
        print_status(f"  [FIG 3] Model comparison plotted -> {fpath.name}", "SUCCESS")

    # ====================================================================
    # FIGURE 4: Conformal scaling factor A(z)
    # ====================================================================
    if step04:
        fig, ax = plt.subplots(figsize=(7, 5))
        z_range = np.linspace(0, 0.5, 200)
        phi0_lab = -0.013
        n_lab = 1.0
        beta = tep_const.BETA_A  # -1.0, locked lab-scale convention
        a_lab = [math.exp(beta * phi0_lab * (1 + z)**n_lab) for z in z_range]

        ax.plot(z_range, a_lab, "r-", lw=2, label=f"TEP: phi0={phi0_lab}, n={n_lab}")
        ax.axhline(1.0, color="gray", ls="--", label="LCDM (A=1)")

        # Mark A(z) for actual events
        if events:
            z_evt = [e["redshift"] for e in events]
            a_evt = [e.get("scaling_factor_A", 1.0) for e in events]
            ax.scatter(z_evt, a_evt, s=30, color="#2E86AB", alpha=0.5, zorder=5, label="GW events")

        ax.set_xlabel("Redshift z")
        ax.set_ylabel("Conformal factor A(z)")
        ax.set_title("TEP Redshift-Dependent Conformal Scaling")
        ax.legend(loc="lower right")
        ax.set_xlim(0, max(z_range))
        ax.set_ylim(0.93, 1.01)
        fig.tight_layout()
        fpath = FIGURES_DIR / "fig_04_conformal_scaling.png"
        fig.savefig(fpath, dpi=200)
        plt.close(fig)
        figures.append({"figure_number": 4, "title": "Conformal Scaling A(z)", "file": str(fpath), "status": "PLOTTED"})
        print_status(f"  [FIG 4] Conformal scaling plotted -> {fpath.name}", "SUCCESS")

    # ====================================================================
    # FIGURE 5: MCMC Posterior Corner Plot
    # ====================================================================
    samples_file = RESULTS_DIR / "step_06_joint_posterior_samples.npy"
    if samples_file.exists():
        import corner
        flat_samples = np.load(samples_file)
        labels = ["H0 (km/s/Mpc)", "phi0", "n", "beta"]
        lab_truth = [None, -0.013, 1.0, -1.0]  # Lab-calibrated values

        fig = corner.corner(
            flat_samples,
            labels=labels,
            quantiles=[0.16, 0.50, 0.84],
            show_titles=True,
            title_kwargs={"fontsize": 12},
            label_kwargs={"fontsize": 11},
            truths=lab_truth,
            truth_color="red",
            color="steelblue",
            hist_kwargs={"density": True},
        )
        fig.suptitle("TEP Joint Fit Posterior: P(H0, phi0, n, beta | GW data)", fontsize=13, y=1.02)
        fpath = FIGURES_DIR / "fig_05_corner_posterior.png"
        fig.savefig(fpath, dpi=200, bbox_inches="tight")
        plt.close(fig)
        figures.append({"figure_number": 5, "title": "MCMC Posterior Corner Plot", "file": str(fpath), "status": "PLOTTED"})
        print_status(f"  [FIG 5] Corner posterior plotted -> {fpath.name}", "SUCCESS")

    plotted_count = sum(1 for f in figures if f["status"] == "PLOTTED")

    result = {
        "step": "09",
        "title": "Generate Figures",
        "status": "COMPLETE" if plotted_count > 0 else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": f"{plotted_count} figures generated from real pipeline data using matplotlib.",
        "figures": figures,
        "figures_dir": str(FIGURES_DIR.relative_to(PROJECT_ROOT)),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 09] Complete. {plotted_count} figures written to {FIGURES_DIR}", "SUCCESS")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_09_generate_figures", log_dir / "step_09_generate_figures.log")
    set_step_logger(logger)
    main()