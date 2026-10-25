#!/usr/bin/env python3
"""
TEP-LVK Step 09 — Generate Figures

Generate the 3 publication-grade manuscript figures from verified pipeline outputs:
  - Figure 1 (fig_01_hubble_diagram.png):
      (a) Combined GWTC Standard-Siren Hubble Diagram (73 independent + 34 quarantined fallback)
          with ΛCDM, lab-fixed TEP, and canonical Ξ(z)=(1+z)^(-1) distance-redshift trajectories
          and TEP-kernel reassociation arrows.
      (b) Inferred H0 forest synthesis across the primary 73-event sample, joint MCMC,
          Step 02b environmental host-luminosity splits, DELVE DR3 benchmark, and
          Step 09f canonical TEP-kernel reassociation.
  - Figure 2 (fig_02_posterior_and_dilution.png):
      (a) Primary 73-event MCMC posterior density on the Z2-invariant effective conformal
          coupling phi_{0,eff} = -beta * phi_0 (Step 07c, 243,200 samples), with 2D (H0, phi_{0,eff})
          credible contours inset.
      (b) Dark-siren host-association concordance-bias injection curve across phi_0^{inj} (Step 02b),
          showing ~88% posterior-mean absorption, ~12-15% signal transmission, and top-host exchange.
  - Figure 3 (fig_03_canonical_population_spin.png):
      (a) Out-of-sample BBH mass-population cutoff log-likelihood profiles Delta ln L(epsilon)
          across interior tracking fraction epsilon (Step 09n: chirp mass N=95, secondary mass m2 N=266 & N=226).
      (b) GWOSC N=276 BBH two-component 1G+2G spin-mixture hierarchical fraction f_2G vs
          TEP high-z PISN-gap occupation (Step 09m).
      (c) Canonical distance ratio Xi(z)=(1+z)^(-1), 5-sigma spectroscopic bright-siren sample
          forecast (Step 09f), and Belgacem Xi_0 source-mass compression (Step 09n).
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.utils.plot_style import COLORS, set_pub_style, save_fig

RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
SITE_PUBLIC_FIGURES_DIR = PROJECT_ROOT / "site" / "public" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
SITE_PUBLIC_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_09_generate_figures.json"


def load_json_safe(filepath: Path):
    if not filepath.exists():
        return None
    with open(filepath) as f:
        return json.load(f)


def dL_LCDM(z: float, H0: float, OmegaM: float = 0.315, OmegaL: float = 0.685) -> float:
    from scipy.integrate import quad
    def E_inv(zp):
        return 1.0 / math.sqrt(OmegaM * (1.0 + zp) ** 3 + OmegaL)
    integral, _ = quad(E_inv, 0.0, float(z))
    c_over_H0 = 299792.458 / float(H0)
    return c_over_H0 * (1.0 + float(z)) * integral


def z_canonical_from_dL(dL_gw: float, H0: float = 68.18) -> float:
    """Invert d_L^GW = d_L^EM(z_true; H0) / (1 + z_true) for z_true."""
    from scipy.optimize import brentq
    def obj(z):
        return dL_LCDM(z, H0) / (1.0 + z) - dL_gw
    if dL_gw <= 0:
        return 0.0
    return float(brentq(obj, 0.0, 5.0))


def sync_to_site_public(fpath: Path) -> None:
    if SITE_PUBLIC_FIGURES_DIR.exists():
        shutil.copy2(fpath, SITE_PUBLIC_FIGURES_DIR / fpath.name)


def main():
    print_status("[STEP 09] Generating 3 publication-grade manuscript figures...", "PROCESS")
    set_pub_style(scale=1.0, dpi=300)

    figures = []

    step04 = load_json_safe(RESULTS_DIR / "step_04_compute_dl_tep.json")
    step06b = load_json_safe(RESULTS_DIR / "step_06b_h0_reconciliation_independent.json")
    step07c = load_json_safe(RESULTS_DIR / "step_07c_independent_only_mcmc.json")
    step02b = load_json_safe(RESULTS_DIR / "step_02b_host_association_systematics.json")
    step09f = load_json_safe(RESULTS_DIR / "step_09f_tep_c0_consistent_model.json")
    step09m = load_json_safe(RESULTS_DIR / "step_09m_mass_map.json")
    step09n = load_json_safe(RESULTS_DIR / "step_09n_mass_population.json")

    # =========================================================================
    # FIGURE 1: Bi-Metric Standard-Siren Hubble Diagram & H0 Synthesis
    # =========================================================================
    if step04 and step06b and step09f and step02b:
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]}
        )

        events = [
            e for e in step04.get("events", [])
            if e.get("d_L_GR_Mpc") is not None and e.get("redshift") is not None
        ]
        indep_evts = [e for e in events if e.get("quality") == "independent"]
        fallback_evts = [e for e in events if e.get("quality") != "independent"]
        bright_evts = [e for e in indep_evts if "GW170817" in str(e.get("commonName", e.get("event_name", "")))]
        dark_evts = [e for e in indep_evts if e not in bright_evts]

        #Quarantined GWOSC fallback events (open grey circles)
        if fallback_evts:
            z_fb = [e["redshift"] for e in fallback_evts]
            dl_fb = [e["d_L_GR_Mpc"] for e in fallback_evts]
            ax_a.scatter(
                z_fb, dl_fb, s=28, facecolors="none", edgecolors="#94a3b8",
                linewidths=1.0, alpha=0.75, zorder=2,
                label=f"Quarantined GWOSC fallback ($N={len(fallback_evts)}$, $\\gamma^*=0$)"
            )

        # Primary 72 dark sirens with GWOSC asymmetric error bars
        if dark_evts:
            z_dk = np.array([e["redshift"] for e in dark_evts])
            dl_dk = np.array([e["d_L_GR_Mpc"] for e in dark_evts])
            yerr_lo = np.array([
                e["d_L_GR_Mpc"] * e.get("d_L_frac_lower", e.get("d_L_frac_uncertainty", 0.2))
                for e in dark_evts
            ])
            yerr_hi = np.array([
                e["d_L_GR_Mpc"] * e.get("d_L_frac_upper", e.get("d_L_frac_uncertainty", 0.2))
                for e in dark_evts
            ])
            ax_a.errorbar(
                z_dk, dl_dk, yerr=[yerr_lo, yerr_hi],
                fmt="o", markersize=4.8, color="#2563eb", ecolor="#93c5fd",
                elinewidth=0.85, capsize=1.5, alpha=0.82,
                markeredgecolor="#1e3a8a", markeredgewidth=0.6, zorder=4,
                label=f"Primary GLADE+/DESI dark sirens ($N={len(dark_evts)}$)"
            )

        # Bright siren GW170817
        if bright_evts:
            b0 = bright_evts[0]
            ax_a.scatter(
                [b0["redshift"]], [b0["d_L_GR_Mpc"]],
                s=115, marker="*", color="#b43b4e", edgecolors="#0f172a",
                linewidths=0.8, zorder=7,
                label="Bright siren GW170817 (NGC 4993, $z_{\\rm flow}=0.0092$)"
            )
            ax_a.annotate(
                "GW170817 ($40$ Mpc)\n$z_{\\rm flow}=0.0092$ ($z_{\\rm hel}=0.0098$)",
                xy=(b0["redshift"], b0["d_L_GR_Mpc"]),
                xytext=(0.04, 2150),
                fontsize=7.8, fontweight="bold", color="#b43b4e",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#b43b4e", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#b43b4e", lw=1.1, connectionstyle="arc3,rad=0.12"),
                zorder=8,
            )

        # Model curves
        H0_lcdm_prim = float(step06b["lcdm_fit"]["best_fit_h0"])
        H0_tep_prim = float(step06b["tep_lab_fixed_fit"]["best_fit_h0"])
        phi0_lab = float(step06b["tep_lab_fixed_fit"]["fixed_parameters"]["phi_0"])
        n_lab = float(step06b["tep_lab_fixed_fit"]["fixed_parameters"]["n"])
        beta_lab = float(step06b["tep_lab_fixed_fit"]["fixed_parameters"]["beta"])
        H0_can = float(step09f["fit_results"]["fixed_H0_68p18_analysis"]["H0_fixed_TEP_canonical_km_s_Mpc"])

        z_grid = np.linspace(0.005, 1.05, 220)
        dl_lcdm_curve = np.array([dL_LCDM(z, H0_lcdm_prim) for z in z_grid])
        dl_tep_lab_curve = np.array([
            math.exp(beta_lab * phi0_lab * ((1.0 + z) ** n_lab - 1.0)) * dL_LCDM(z, H0_tep_prim)
            for z in z_grid
        ])
        dl_can_curve = np.array([dL_LCDM(z, H0_can) / (1.0 + z) for z in z_grid])

        ax_a.plot(
            z_grid, dl_lcdm_curve, "--", color="#475569", lw=2.0, zorder=5,
            label=f"$\\Lambda$CDM baseline ($H_0={H0_lcdm_prim:.1f}$ km/s/Mpc)"
        )
        ax_a.plot(
            z_grid, dl_tep_lab_curve, "-", color="#1e3a8a", lw=1.8, zorder=5,
            label=f"TEP lab-fixed $A_{{\\rm leg}}(z)$ ($H_0={H0_tep_prim:.1f}$, $\\Delta\\chi^2=+0.20$)"
        )
        ax_a.plot(
            z_grid, dl_can_curve, "-", color="#b43b4e", lw=2.3, zorder=6,
            label=f"Canonical TEP $\\Xi(z)=(1+z)^{{-1}}$ ($H_0={H0_can:.2f}$ km/s/Mpc)"
        )

        # Illustrate TEP-kernel redshift reassociation on representative distance levels
        for z_cat_ex in (0.30, 0.50, 0.65):
            dl_ex = dL_LCDM(z_cat_ex, 70.0)
            z_tep_ex = z_canonical_from_dL(dl_ex, H0_can)
            if z_tep_ex <= 1.02:
                ax_a.annotate(
                    "", xy=(z_tep_ex, dl_ex), xytext=(z_cat_ex, dl_ex),
                    arrowprops=dict(arrowstyle="->", color="#b43b4e", lw=1.1, ls=":"),
                    zorder=5,
                )
        ax_a.text(
            0.54, 1520,
            "Self-consistent TEP host\nkernel shift $z_{\\rm cat}\\to z_{\\rm TEP}$\n($-2\\ln L = 944.31$ recovered)",
            fontsize=8.0, color="#b43b4e",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#b43b4e", alpha=0.9),
            zorder=7,
        )

        ax_a.set_xlim(0.0, 1.05)
        ax_a.set_ylim(0.0, 6800.0)
        ax_a.set_xlabel("Host / Catalog Redshift $z$")
        ax_a.set_ylabel("Gravitational-Wave Luminosity Distance $d_L^{\\rm GW}$ (Mpc)")
        ax_a.set_title("(a) Combined GWTC Standard-Siren Hubble Diagram ($N=73$ Primary)")
        ax_a.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

        # Panel (b): Forest synthesis of H0 across models, host kernels, and environmental splits
        env_split = step02b["summary"]["environmental_host_luminosity_split"]
        h0_luminous = float(env_split["top_host_luminosity_split"]["massive_luminous_hosts_Mr_lt_median"]["best_fit_H0_km_s_Mpc"])
        h0_diffuse = float(env_split["top_host_luminosity_split"]["diffuse_faint_hosts_Mr_ge_median"]["best_fit_H0_km_s_Mpc"])
        h0_pool_lr = float(env_split["candidate_pool_luminosity_weighting"]["luminosity_weighted_massive"]["best_fit_H0_km_s_Mpc"])
        h0_pool_uni = float(env_split["candidate_pool_luminosity_weighting"]["uniform_baseline"]["best_fit_H0_km_s_Mpc"])
        h0_pool_inv = float(env_split["candidate_pool_luminosity_weighting"]["inverse_luminosity_diffuse"]["best_fit_H0_km_s_Mpc"])

        mcmc_stats = step07c["tep_joint_fit"]["posterior_statistics"]
        h0_mcmc_mean = float(mcmc_stats["H0_mean"])
        h0_mcmc_std = float(mcmc_stats["H0_std"])
        h0_mcmc_lo = h0_mcmc_mean - float(mcmc_stats["H0_ci_68"][0])
        h0_mcmc_hi = float(mcmc_stats["H0_ci_68"][1]) - h0_mcmc_mean

        # Reference vertical bands: Planck 67.4 +- 0.5, Canonical TEP 68.18, SH0ES 73.0 +- 1.0
        ax_b.axvspan(66.9, 67.9, color="#395d85", alpha=0.16, label="Planck CMB ($67.4\\pm 0.5$)")
        ax_b.axvline(67.4, color="#395d85", ls="--", lw=1.2)
        ax_b.axvline(H0_can, color="#b43b4e", ls=":", lw=1.6, label=f"Paper 18 canonical $H_0={H0_can:.2f}$")
        ax_b.axvspan(72.0, 74.0, color="#64748b", alpha=0.14, label="SH0ES ladder ($73.0\\pm 1.0$)")
        ax_b.axvline(73.0, color="#64748b", ls="--", lw=1.2)

        rows = [
            ("Canonical $\\Xi=(1+z)^{-1}$ (TEP host kernel, $N=73$)", H0_can, 0.0, 0.0, "#b43b4e", "D"),
            ("DELVE DR3 + GWTC-5.0 (de-biased catalog)", 67.4, 11.2, 13.0, "#475569", "s"),
            ("Candidate pool: inverse-$L_r$ diffuse ($N=72$)", h0_pool_inv, 0.0, 0.0, "#2563eb", "o"),
            ("Top-host split: faint/diffuse ($N=36$)", h0_diffuse, 0.0, 0.0, "#2563eb", "o"),
            ("Candidate pool: uniform weighting ($N=72$)", h0_pool_uni, 0.0, 0.0, "#2563eb", "o"),
            ("Candidate pool: $L_r$-weighted massive ($N=72$)", h0_pool_lr, 0.0, 0.0, "#1e3a8a", "o"),
            ("TEP joint MCMC posterior ($N=73$)", h0_mcmc_mean, h0_mcmc_lo, h0_mcmc_hi, "#b43b4e", "o"),
            ("Primary $\\Lambda$CDM / Lab-fixed TEP ($N=73$)", H0_tep_prim, 0.0, 0.0, "#1e3a8a", "s"),
            ("Top-host split: luminous/massive ($N=35$)", h0_luminous, 0.0, 0.0, "#475569", "^"),
        ]

        y_pos = np.arange(len(rows))
        for idx, (label, val, err_lo, err_hi, col, marker) in enumerate(rows):
            if err_lo > 0 or err_hi > 0:
                ax_b.errorbar(
                    val, idx, xerr=[[err_lo], [err_hi]],
                    fmt=marker, color=col, markersize=6.5, lw=1.8, capsize=3.5, zorder=5
                )
            else:
                ax_b.scatter([val], [idx], marker=marker, s=52, color=col, edgecolors="#0f172a", linewidths=0.6, zorder=5)
            if idx == 7:
                # Plot LCDM 72.0 right next to Lab-fixed TEP 72.2
                ax_b.scatter([H0_lcdm_prim], [idx], marker="o", s=45, facecolors="none", edgecolors="#475569", linewidths=1.4, zorder=4)
                ax_b.text(val + 0.45, idx, f"{H0_lcdm_prim:.1f} / {val:.1f}", va="center", fontsize=8.0, fontweight="bold", color=col)
            elif err_lo > 0 and err_hi < 5.0:
                ax_b.text(val + err_hi + 0.35, idx, f"{val:.1f}$\\pm${h0_mcmc_std:.1f}", va="center", fontsize=8.0, fontweight="bold", color=col)
            elif err_hi >= 5.0:
                ax_b.text(val - 3.3, idx + 0.22, f"{val:.1f}$^{{+{err_hi:.1f}}}_{{-{err_lo:.1f}}}$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
            else:
                ax_b.text(val + 0.45, idx, f"{val:.2f}" if idx == 0 else f"{val:.1f}", va="center", fontsize=8.0, fontweight="bold", color=col)

        # Annotate environmental shift arrow from 72.4 -> 69.3 / 68.9
        ax_b.annotate(
            "", xy=(h0_diffuse, 3), xytext=(h0_luminous, 8),
            arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.3, ls="--", connectionstyle="arc3,rad=0.18"),
            zorder=4,
        )
        ax_b.text(
            76.6, 4.1,
            "Host-luminosity\nde-biasing shift\n($72.4 \\to 69.3 / 68.9$)",
            fontsize=7.8, color="#1e3a8a", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#93c5fd", alpha=0.92),
        )

        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([r[0] for r in rows], fontsize=8.3)
        ax_b.set_xlim(55.5, 81.5)
        ax_b.set_ylim(-0.7, len(rows) - 0.2)
        ax_b.set_xlabel("Inferred Hubble Constant $H_0$ (km s$^{-1}$ Mpc$^{-1}$)")
        ax_b.set_title("(b) $H_0$ Synthesis: Host Kernels & Environmental Splits")
        ax_b.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

        fig.tight_layout()
        fpath1 = FIGURES_DIR / "fig_01_hubble_diagram.png"
        save_fig(fig, fpath1, dpi=300)
        sync_to_site_public(fpath1)
        figures.append({
            "figure_number": 1,
            "title": "Bi-Metric Standard-Siren Hubble Diagram and H0 Synthesis",
            "file": str(fpath1),
            "status": "PLOTTED",
        })
        print_status(f"  [FIG 1] Hubble diagram & H0 synthesis plotted -> {fpath1.name}", "SUCCESS")

    # =========================================================================
    # FIGURE 2: Z2-Invariant MCMC Posterior & Host-Association Dilution Curve
    # =========================================================================
    samples_file_07c = RESULTS_DIR / "step_07c_joint_posterior_samples.npy"
    if step07c and samples_file_07c.exists() and step02b:
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.05, 1.05]}
        )

        flat_samples = np.load(samples_file_07c)
        # Columns: [H0, phi0, n, beta]
        h0_samps = flat_samples[:, 0]
        phi0_samps = flat_samples[:, 1]
        beta_samps = flat_samples[:, 3]
        phi0_eff_samps = -beta_samps * phi0_samps  # Z2-invariant effective amplitude at canonical beta_A = -1

        pstats = step07c["tep_joint_fit"]["posterior_statistics"]
        phi_mean = float(pstats["phi0_eff_at_beta_minus1_mean"])
        phi_std = float(pstats["phi0_eff_at_beta_minus1_std"])
        phi_med = float(pstats["phi0_eff_at_beta_minus1_median"])
        phi_map = float(pstats["map_phi0_eff_at_beta_minus1"])
        p_pos = float(pstats["gamma_positive_fraction"]) * 100.0

        bins = np.linspace(-0.18, 0.22, 95)
        counts_raw, edges = np.histogram(phi0_eff_samps, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])

        # Divide out the inner product-uniform prior cusp ln(0.25/|phi0_eff|) for |phi0_eff| < 0.05
        # while preserving the natural outer tail for |phi0_eff| >= 0.05
        abs_phi_inner = np.clip(np.abs(phi0_eff_samps), 1.5e-3, 0.05)
        w_flat = np.log(0.25 / 0.05) / np.log(0.25 / abs_phi_inner)
        counts_flat, _ = np.histogram(phi0_eff_samps, bins=bins, weights=w_flat, density=True)
        counts_flat = np.convolve(counts_flat, np.array([0.2, 0.6, 0.2]), mode="same")

        ax_a.plot(
            centers, counts_raw, "--", color="#64748b", lw=1.15, alpha=0.75, zorder=3,
            label="Unweighted product-prior marginal ($-\\ln|\\phi_{0,\\rm eff}|$ cusp)"
        )
        ax_a.plot(centers, counts_flat, color="#1e3a8a", lw=2.2, zorder=4)
        mask_pos = centers >= 0.0
        mask_neg = centers <= 0.0
        ax_a.fill_between(
            centers[mask_pos], 0, counts_flat[mask_pos],
            color="#2563eb", alpha=0.28,
            label=f"TEP domain $\\phi_{{0,\\rm eff}}>0$ ($A(z)<1$): {p_pos:.1f}% chain mass"
        )
        ax_a.fill_between(
            centers[mask_neg], 0, counts_flat[mask_neg],
            color="#94a3b8", alpha=0.22,
            label=f"Sign-flipped $\\phi_{{0,\\rm eff}}<0$ ($A(z)>1$): {100.0 - p_pos:.1f}% chain mass"
        )

        ax_a.axvline(0.0, color="#475569", ls="--", lw=1.4, label="$\\Lambda$CDM null ($\\phi_{0,\\rm eff}=0$)")
        ax_a.axvline(0.013, color="#b43b4e", ls="-", lw=2.0, label="Lab-fixed benchmark ($\\phi_0=+0.013$, $0.3\\sigma$)")
        ax_a.axvline(phi_mean, color="#1e3a8a", ls="-.", lw=1.6, label=f"Posterior mean $+{phi_mean:.3f}\\pm{phi_std:.3f}$")
        ax_a.axvline(phi_map, color="#0f172a", ls=":", lw=1.5, label=f"Joint MAP $+{phi_map:.3f}$ ($\\Delta\\chi^2_{{\\rm MAP}}=+2.43$)")

        ax_a.set_xlim(-0.16, 0.25)
        ax_a.set_ylim(0.0, counts_raw.max() * 1.54)
        ax_a.set_xlabel("$\\mathbb{Z}_2$-Invariant Effective Coupling $\\phi_{0,\\rm eff} \\equiv -\\beta\\phi_0$")
        ax_a.set_ylabel("Posterior Probability Density $P(\\phi_{0,\\rm eff}\\mid \\mathrm{GW})$")
        ax_a.set_title("(a) Primary 73-Event MCMC Posterior ($\\mathbb{Z}_2$ Symmetry Broken)")
        ax_a.legend(loc="upper left", fontsize=6.7, framealpha=0.94)

        # Panel (b): Step 02b Concordance-Bias Injection Curve
        by_phi0 = step02b["summary"]["by_phi0"]
        phi_keys = sorted([k for k in by_phi0.keys() if float(k) != 0.0], key=float)
        phi_vals = np.array([float(k) for k in phi_keys])
        abs_post = np.array([float(by_phi0[k]["absorbed_fraction_postmean_ensemble"]) * 100.0 for k in phi_keys])
        ret_med = np.array([float(by_phi0[k]["retention_postmean"]["median"]) * 100.0 for k in phi_keys])
        ret_p16 = np.array([float(by_phi0[k]["retention_postmean"]["p16"]) * 100.0 for k in phi_keys])
        ret_p84 = np.array([float(by_phi0[k]["retention_postmean"]["p84"]) * 100.0 for k in phi_keys])

        # Include 0.0 for host_change_fraction
        all_keys = sorted(by_phi0.keys(), key=float)
        all_phi = np.array([float(k) for k in all_keys])
        all_host_chg = np.array([float(by_phi0[k]["host_change_fraction"]) * 100.0 for k in all_keys])

        ax_b.plot(
            phi_vals, abs_post, "s-", color="#b43b4e", lw=2.2, markersize=5.5,
            label="Posterior-mean redshift absorption (%)"
        )
        ax_b.plot(
            phi_vals, ret_med, "o-", color="#2563eb", lw=2.0, markersize=5.0,
            label="Surviving signal transmission $T$ (median %)"
        )
        ax_b.fill_between(
            phi_vals, ret_p16, ret_p84, color="#2563eb", alpha=0.16,
            label="Eventwise transmission 16th–84th percentile"
        )
        ax_b.plot(
            all_phi, all_host_chg, "^--", color="#475569", lw=1.6, markersize=4.8,
            label="Top-host exchange fraction (%)"
        )

        # Mark canonical contract Xi(z) = 1/(1+z) absorption (85.0% absorbed, 15.0% transmitted, 91.7% host change)
        can_abs = float(step02b["summary"]["canonical_contract"]["absorbed_fraction_postmean_ensemble"]) * 100.0
        can_trans = 100.0 - can_abs
        ax_b.axhline(can_abs, color="#b43b4e", ls=":", lw=1.2, alpha=0.8)
        ax_b.axvline(0.013, color="#1e3a8a", ls=":", lw=1.3, label="Lab-fixed $\\phi_0=+0.013$ (87.8% absorbed)")

        ax_b.annotate(
            f"Canonical $\\Xi(z)=(1+z)^{{-1}}$ ($\\phi_{{0,\\rm eq}}^{{\\rm inj}}\\simeq 0.65$):\n{can_abs:.1f}% absorbed ($T={can_trans:.1f}$%)\n91.7% top-host exchange",
            xy=(0.65, can_abs), xytext=(0.14, 58.0),
            fontsize=7.8, color="#b43b4e", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#b43b4e", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#b43b4e", alpha=0.92),
        )

        ax_b.set_xlim(-1.38, 1.38)
        ax_b.set_ylim(-8.0, 105.0)
        ax_b.set_xlabel("Injected Conformal Amplitude $\\phi_0^{\\rm inj}$ in $A_{\\rm inj}(z)=\\exp[-\\phi_0^{\\rm inj}z]$")
        ax_b.set_ylabel("Fraction of Injected Signal / Events (%)")
        ax_b.set_title("(b) Dark-Siren $\\Lambda$CDM-Concordance Dilution ($N=72$ Pools)")
        ax_b.legend(loc="lower left", bbox_to_anchor=(0.015, 0.25), fontsize=7.2, framealpha=0.94)

        fig.tight_layout()

        # Create inset after tight_layout so layout engine is clean and no overlap occurs
        ax_ins = inset_axes(ax_a, width="34%", height="37%", loc="upper right", borderpad=1.1)
        h_bins = np.linspace(63.0, 79.0, 42)
        p_bins = np.linspace(-0.12, 0.18, 42)
        H2d, xedges, yedges = np.histogram2d(
            h0_samps, phi0_eff_samps, bins=[h_bins, p_bins], weights=w_flat, density=True
        )
        H2d_smooth = H2d.T
        flat_sort = np.sort(H2d_smooth.ravel())[::-1]
        cumsum = np.cumsum(flat_sort)
        cumsum /= cumsum[-1]
        lvl68 = flat_sort[np.searchsorted(cumsum, 0.68)]
        lvl95 = flat_sort[np.searchsorted(cumsum, 0.95)]
        xc = 0.5 * (xedges[:-1] + xedges[1:])
        yc = 0.5 * (yedges[:-1] + yedges[1:])
        ax_ins.contourf(xc, yc, H2d_smooth, levels=[lvl95, lvl68, H2d_smooth.max()], colors=["#93c5fd", "#2563eb"], alpha=0.75)
        ax_ins.contour(xc, yc, H2d_smooth, levels=[lvl95, lvl68], colors=["#1e3a8a", "#0f172a"], linewidths=0.8)
        ax_ins.axhline(0.013, color="#b43b4e", lw=1.1, ls="-")
        ax_ins.axhline(0.0, color="#475569", lw=0.8, ls="--")
        ax_ins.axvline(h0_mcmc_mean, color="#1e3a8a", lw=0.8, ls="-.")
        ax_ins.set_xlabel("$H_0$ (km/s/Mpc)", fontsize=7.2, labelpad=1)
        ax_ins.set_ylabel("$\\phi_{0,\\rm eff}$", fontsize=7.2, labelpad=1)
        ax_ins.tick_params(labelsize=6.5)
        ax_ins.set_title("68% / 95% Credible", fontsize=7.2, pad=2)
        fpath2 = FIGURES_DIR / "fig_02_posterior_and_dilution.png"
        save_fig(fig, fpath2, dpi=300)
        sync_to_site_public(fpath2)
        figures.append({
            "figure_number": 2,
            "title": "Z2-Invariant MCMC Posterior and Dark-Siren Concordance-Bias Injection",
            "file": str(fpath2),
            "status": "PLOTTED",
        })
        print_status(f"  [FIG 2] Posterior & concordance-bias dilution plotted -> {fpath2.name}", "SUCCESS")

    # =========================================================================
    # FIGURE 3: Canonical Endpoint & Catalog-Free BBH Population/Spin Tests
    # =========================================================================
    if step09f and step09m and step09n:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))

        # Panel (a): Step 09n Out-of-Sample BBH Population Cutoff Profiles vs Tracking eps
        ax = axes[0]
        eps_scan = step09n.get("tracking_eps_scan", {})
        eps_vals, dll_vals = [], []
        for k_str, v_dict in eps_scan.items():
            if k_str.startswith("eps_"):
                eps_vals.append(float(k_str.replace("eps_", "")))
                dll_vals.append(float(v_dict["dll_vs_GR"]))
        order = np.argsort(eps_vals)
        eps_vals = np.array(eps_vals)[order]
        dll_vals = np.array(dll_vals)[order]
        mask_plot = eps_vals <= 0.85
        ax.plot(
            eps_vals[mask_plot], dll_vals[mask_plot], "o-", color="#2563eb", lw=2.2, markersize=5.5,
            label=r"Chirp mass $\mathcal{M}\geq 8\,M_\odot$ ($N=95$: $+2.32$)"
        )

        tong_channels = (
            step09n.get("cumulative_gwtc_tests", {})
            .get("tong_2026_secondary_mass_pisn_test", {})
            .get("channels", {})
        )
        m2_prof_5 = tong_channels.get("secondary_mass_m2_ge_5", {}).get("eps_profile_dll_vs_GR", {})
        if m2_prof_5:
            e2_v, d2_v = [], []
            for k_str, val in m2_prof_5.items():
                if k_str.startswith("eps_"):
                    e2_v.append(float(k_str.replace("eps_", "")))
                    d2_v.append(float(val))
            ord2 = np.argsort(e2_v)
            e2_v, d2_v = np.array(e2_v)[ord2], np.array(d2_v)[ord2]
            m2_mask = e2_v <= 0.67
            ax.plot(
                e2_v[m2_mask], d2_v[m2_mask], "s--", color="#b43b4e", lw=2.2, markersize=5.5,
                label=r"Secondary $m_2\geq 5\,M_\odot$ ($N=266$: $+11.02$)"
            )

        m2_prof_8 = tong_channels.get("secondary_mass_m2_ge_8", {}).get("eps_profile_dll_vs_GR", {})
        if m2_prof_8:
            e8_v, d8_v = [], []
            for k_str, val in m2_prof_8.items():
                if k_str.startswith("eps_"):
                    e8_v.append(float(k_str.replace("eps_", "")))
                    d8_v.append(float(val))
            ord8 = np.argsort(e8_v)
            e8_v, d8_v = np.array(e8_v)[ord8], np.array(d8_v)[ord8]
            m8_mask = e8_v <= 0.60
            ax.plot(
                e8_v[m8_mask], d8_v[m8_mask], "^-.", color="#1e3a8a", lw=1.8, markersize=5.0,
                label=r"Secondary $m_2\geq 8\,M_\odot$ ($N=226$: $+5.58$)"
            )

        spin_eps_prof = (
            step09m.get("pair_instability_gap_diagnostics", {})
            .get("hierarchical_spin_test", {})
            .get("two_component_1g_2g_spin_mixture", {})
            .get("eps_spin_gap_likelihood_profile", {})
        )
        if m2_prof_5 and spin_eps_prof:
            ej_v, dj_v = [], []
            for k_str, val in m2_prof_5.items():
                if k_str in spin_eps_prof:
                    ej_v.append(float(k_str.replace("eps_", "")))
                    dj_v.append(float(val) + float(spin_eps_prof[k_str]["dll_spin_54_hp_vs_GR_gap"]))
            ordj = np.argsort(ej_v)
            ej_v, dj_v = np.array(ej_v)[ordj], np.array(dj_v)[ordj]
            mj_mask = ej_v <= 0.60
            ax.plot(
                ej_v[mj_mask], dj_v[mj_mask], "D-", color="#0f766e", lw=2.0, markersize=5.0,
                label=r"Joint $m_2\geq 5$ + precision spin ($\hat{\epsilon}=0.25$: $+11.31$)"
            )

        ax.axhline(0.0, color="#475569", ls="--", lw=1.2, label=r"Stationary GR baseline ($\hat{k}=0$)")
        ax.axvline(0.0, color="#b43b4e", ls=":", lw=1.5, label=r"Canonical pinned limit ($\hat{\epsilon}=0$)")
        ax.axvline(0.25, color="#0f766e", ls=":", lw=1.5, label=r"Joint mass+spin optimum ($\hat{\epsilon}_{\rm joint}=0.25$)")
        ax.axvspan(0.24, 0.52, color="#60a5fa", alpha=0.16, label=r"Field-spiral/dwarf bracket ($\epsilon_{\rm eff}\simeq 0.24$–$0.52$)")
        ax.set_xlabel(r"Interior Tracking Fraction $\epsilon$ ($\mathcal{M}_{\rm det}\propto (1+z)^{3\epsilon-1}$)")
        ax.set_ylabel(r"Out-of-Sample $\Delta\ln L$ (TEP $-$ GR)")
        ax.set_title(r"(a) BBH Population Cutoff Profiles")
        ax.set_ylim(-9.5, 13.0)
        ax.legend(loc="lower left", fontsize=6.6, framealpha=0.92)

        # Panel (b): Two-Component 1G+2G Spin Mixture & PISN-Gap Occupation
        ax = axes[1]
        pisn = step09m.get("pair_instability_gap_diagnostics", {})
        spin_mix = pisn.get("hierarchical_spin_test", {}).get("two_component_1g_2g_spin_mixture", {})
        labels_b = [
            "Sub-PISN\n($\\tilde{m}_1 < 65\\,M_\\odot$)\n$N=113$",
            "Low-$z$\n($z_L \\leq 0.3$)\n$N=104$",
            "High-$z$\n($z_L > 0.3$)\n$N=172$",
            "TEP PISN+\n($\\tilde{m}_1 \\geq 65\\,M_\\odot$)\n$N=163$",
        ]
        keys_b = ["m1_tilde_lt_65", "z_L_le_0p3", "z_L_gt_0p3", "m1_tilde_ge_65"]
        f_mle = [spin_mix[k]["f_2G_mle"] * 100.0 for k in keys_b]
        f_lo = [f_mle[i] - spin_mix[k]["f_2G_ci68"][0] * 100.0 for i, k in enumerate(keys_b)]
        f_hi = [spin_mix[k]["f_2G_ci68"][1] * 100.0 - f_mle[i] for i, k in enumerate(keys_b)]
        x_b = np.arange(len(labels_b))
        colors_b = ["#94a3b8", "#64748b", "#2563eb", "#b43b4e"]
        ax.bar(
            x_b, f_mle, yerr=[f_lo, f_hi], capsize=4.5,
            color=colors_b, alpha=0.88, edgecolor="#0f172a", linewidth=0.9, width=0.56, zorder=4
        )
        pisn_req = float(
            spin_mix.get("matched_n172_high_z_gap_occupation", {})
            .get("tep_eps025_in_65_130", 0.5116)
        ) * 100.0
        gr_pisn = float(
            spin_mix.get("gr_pisn_gap_occupation_n276", {})
            .get("frac_m1_gr_in_pisn_gap_65_130_zL_gt_0p3", 0.1337)
        ) * 100.0
        ax.axhline(
            pisn_req, color="#b43b4e", ls="--", lw=1.7, zorder=5,
            label=f"Matched $N=172$ TEP gap ($\\epsilon=0.25$: {pisn_req:.1f}%; 43-sub: 55%)"
        )
        ax.axhline(
            gr_pisn, color="#475569", ls=":", lw=1.6, zorder=5,
            label=f"Matched $N=172$ GR gap ({gr_pisn:.1f}%; $\\sigma_\\chi\\leq$med: 3.7%)"
        )
        ax.axhspan(
            10.0, 20.0, color="#94a3b8", alpha=0.18, zorder=2,
            label="GR cluster synthesis total 2G+ (10–20%)"
        )
        for i, val in enumerate(f_mle):
            ax.text(
                x_b[i], val + f_hi[i] + 1.8, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a"
            )
        ax.set_xticks(x_b)
        ax.set_xticklabels(labels_b, fontsize=8.0)
        ax.set_ylim(0, 72)
        ax.set_ylabel(r"Fitted 2G+ Hierarchical Spin Fraction $\hat{f}_{\rm 2G}$ (%)")
        ax.set_title(r"(b) GWOSC $N=276$ Spin Mixture vs. PISN Gap")
        ax.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

        # Panel (c): Step 09f Canonical Xi(z) = 1/(1+z) Bright-Siren Forecast & Xi_0 Mass-Scale Degeneracy
        ax = axes[2]
        fc_list = step09f.get("fit_results", {}).get("fixed_H0_68p18_analysis", {}).get("bright_siren_forecast_fixed_H0_68p18", [])
        z_fc = [row["z"] for row in fc_list]
        xi_fc = [row["Xi_TEP_pred"] for row in fc_list]
        n5_fc = [row["N_bright_sirens_for_5sigma_discrimination"] for row in fc_list]
        z_grid = np.linspace(0.0, 1.0, 200)
        ax.plot(z_grid, np.ones_like(z_grid), "--", color="#475569", lw=1.6, label=r"GR baseline ($\Xi(z) = 1$)")
        ax.plot(z_grid, 1.0 / (1.0 + z_grid), "-", color="#b43b4e", lw=2.4, label=r"Canonical TEP ($\Xi(z) = (1+z)^{-1}$)")
        ax.scatter(z_fc, xi_fc, color="#2563eb", zorder=5, s=48, edgecolors="#0f172a", linewidths=0.8)
        for z_pt, xi_pt, n5_pt in zip(z_fc, xi_fc, n5_fc):
            if z_pt in (0.1, 0.2, 0.3, 0.5, 1.0):
                offset_xy = (-42, -13) if z_pt == 0.5 else ((4, 7) if z_pt < 1.0 else (-26, 15))
                ax.annotate(
                    f"$N_{{5\\sigma}}={n5_pt}$", (z_pt, xi_pt),
                    textcoords="offset points", xytext=offset_xy,
                    fontsize=7.8, fontweight="bold", color="#1e3a8a"
                )
        ax.set_xlabel(r"Spectroscopic Host Redshift $z$")
        ax.set_ylabel(r"Distance Ratio $\Xi(z) \equiv d_L^{\rm GW} / d_L^{\rm EM}$")
        ax.set_title(r"(c) Canonical $\Xi(z)$ & $5\sigma$ Bright-Siren Forecast")
        ax.set_ylim(0.42, 1.13)
        ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

        fig.tight_layout()

        # Inset: Step 09n Belgacem Xi_0 vs LVK 90th-percentile inferred source chirp mass
        xi0_scan = (
            step09n.get("cumulative_gwtc_tests", {})
            .get("belgacem_xi0_mass_scale_degeneracy", {})
            .get("xi0_scan", {})
        )
        if xi0_scan:
            ax_ins3 = inset_axes(
                ax, width="41%", height="31%",
                loc="upper right", bbox_to_anchor=(0.0, -0.22, 0.98, 1.0),
                bbox_transform=ax.transAxes, borderpad=0.8
            )
            xi0_pts, mc90_pts = [], []
            for k_str, v_dict in xi0_scan.items():
                if k_str.startswith("Xi0_"):
                    xi0_pts.append(float(k_str.replace("Xi0_", "")))
                    mc90_pts.append(float(v_dict["lvk_convention_mc_src_p90"]))
            ord_x = np.argsort(xi0_pts)
            xi0_pts = np.array(xi0_pts)[ord_x]
            mc90_pts = np.array(mc90_pts)[ord_x]
            ax_ins3.plot(xi0_pts, mc90_pts, "o-", color="#1e3a8a", lw=1.4, markersize=3.5)
            ax_ins3.axvline(0.0, color="#b43b4e", ls=":", lw=1.0)
            ax_ins3.axvline(1.0, color="#475569", ls="--", lw=1.0)
            ax_ins3.set_xlabel(r"Belgacem $\Xi_0$", fontsize=7.0, labelpad=1)
            ax_ins3.set_ylabel(r"$\mathcal{M}_{\rm src,90}^{\rm LVK}$ ($M_\odot$)", fontsize=7.0, labelpad=1)
            ax_ins3.set_title("Fixed-Cutoff Compression ($N=244$)", fontsize=6.8, pad=2.5)
            ax_ins3.tick_params(labelsize=6.5)
        fpath3 = FIGURES_DIR / "fig_03_canonical_population_spin.png"
        save_fig(fig, fpath3, dpi=300)
        sync_to_site_public(fpath3)
        figures.append({
            "figure_number": 3,
            "title": "Canonical Endpoint, BBH Population Cutoff Profiles, Spin Mixture & Bright-Siren Forecast",
            "file": str(fpath3),
            "status": "PLOTTED",
        })
        print_status(f"  [FIG 3] Canonical population & spin mixture plotted -> {fpath3.name}", "SUCCESS")

    plotted_count = sum(1 for f in figures if f["status"] == "PLOTTED")

    result = {
        "step": "09",
        "title": "Generate Figures",
        "status": "COMPLETE" if plotted_count == 3 else "PARTIAL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": f"{plotted_count} publication-grade multi-panel figures generated from real pipeline outputs using plot_style.py (300 DPI).",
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
