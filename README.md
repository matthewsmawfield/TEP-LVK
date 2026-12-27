# Temporal Equivalence Principle: A Standard-Siren Test of Bi-Metric Gravitational-Wave Propagation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20572695.svg)](https://doi.org/10.5281/zenodo.20572695)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.8 (Maputo)  
**First published:** 30 September 2026 · **Last updated:** 27 December 2026
**Status:** Preprint  
**DOI:** [10.5281/zenodo.20572695](https://doi.org/10.5281/zenodo.20572695)  
**Website:** [https://mlsmawfield.com/tep/lvk/](https://mlsmawfield.com/tep/lvk/)  
**Paper Series:** TEP Series · Group F (VI. Cosmological Transport, Horizon Boundary & Standard Sirens) · Paper 22 (`F22`)

## Abstract

<!-- Generated from site/components/1_abstract.html; update the manuscript source, then run tools/sync_current_corpus_readmes.py. -->

Standard ΛCDM assumes that gravitational waves and electromagnetic radiation propagate through the same effective distance-redshift relation. The Temporal Equivalence Principle (TEP) predicts a parameter-free canonical bi-metric scaling \(\Xi(z) \equiv d_L^{\rm GW}/d_L^{\rm EM} = (1+z)^{-1}\) and detector-frame mass scaling \(\mathcal{M}_{\rm det}(z) \propto (1+z)^{3\epsilon-1}\) governed by the interior screening-tracking fraction \(\epsilon \in [0,1]\), alongside a perturbative conformal template \(A_{\rm leg}(z) = \exp[\beta_A\phi_0((1+z)ⁿ - 1)]\). Both channels are tested across cumulative LIGO–Virgo–KAGRA catalogs (GWTC-1 through GWTC-6.0, including the O4c release and the 303-siren cosmology sample), bright-siren spectroscopy, and GLADE+/DESI DR1 dark-siren host associations.

Across the cumulative GWTC-1 through GWTC-6.0 binary black hole catalog (\(330\) of \(332\) events with \(m_2 \ge 5\,M_\odot\) within smooth Finn–Chernoff antenna support), the canonical TEP mass-transfer law at the physically motivated benchmark \(\epsilon = 0.25\) (matching the GWTC-1–5.0 \(m_2 \ge 8\,M_\odot\) taper optimum \(\hat\epsilon_{\rm mass} = 0.25\) and Paper 6's zero-parameter star-forming spiral kinetic-screening prediction \(\langle\epsilon_{\rm host}\rangle_{\rm SFR}^{\rm UCD} = 0.236 \pm 0.054\), \(0.243 \pm 0.052\) disk-integrated, within \(0.26\sigma\)) outperforms stationary GR by \(\Delta\ln L = +13.42\) and evolving GR (\(k = -1\)) by \(+4.32\) (\(+20.12\) and \(+11.02\) at \(\epsilon = 0\)). On the stricter \(m_2 \ge 8\,M_\odot\) cut, TEP gains \(+7.97\) vs. \(k = 0\) cumulatively (\(N = 285\); \(+5.58\) on GWTC-1–5.0); on the 34 high-redshift (\(z_L \ge 0.4\)) O4c holdout events, TEP at the \(\epsilon = 0.25\) benchmark gains \(+3.021\) over stationary GR (\(27/34\) events won, \(p = 0.00064\) fixed / \(0.0091\) scan-adjusted; peaking at \(+4.259\) for \(\epsilon = 0.10\)) and \(+1.002\) over \(k = -1\) (\(25/34\) won), while collapsing the O4c discrete chirp-mass ladder phase drift from \(90.2^\circ\) (GR) to \(16.6^\circ\text{--}0.5^\circ\) (TEP). Independently, the event-level \(\chi_{\rm eff}\) spin-dispersion holdout (\(N = 276\), O1–O3 \(\to\) O4) favors TEP by \(\Delta\ln L = +11.32\) jointly with mass taper while reversing GR's \(3.35\sigma\text{--}4.20\sigma\) 1G-remnant to 2G-primary spectral compression (\(D_{\rm KS} = 0.265 \to 0.118\)). In the 66-event O4c joint mass-plus-distance fit with search injections, replacing the phenomenological \((1+z_L)^\gamma\) rate factor with the physically computed population (Step 10e) — proper-time delay-convolved merger rates, Paper 6's environmental tracking distribution, spin-separated formation channels, and TEP-native volume bookkeeping, validated by bidirectional mock injection recovery — decisively excludes the negative-evolution GR mimicry models within the astrophysical rate family (\(k = -2\) at \(-9.4\text{ to }-11.5\), \(k = -3\) at \(-15.8\text{ to }-17.7\)), finds that the full environmental distribution gains \(+2.15\) log-evidence units over fixed \(\epsilon = 0.25\) in the Step 10e environmental-scan validation, and leaves the environmental TEP implementation as the best-performing non-stationary hypothesis (\(-3.36\) relative to stationary GR, where the residual offset reflects the GR-calibrated Madau birth-rate measure rather than the mass transformation in isolation).

In the distance-redshift channel across 73 non-circular sirens, skymap injections show that \(\Lambda\)CDM-gated host selection absorbs \(85\%\text{--}88\%\) of any conformal shift (\(\mathrm{E}[\Delta\chi²_{\rm dark}] \simeq +1.13\) vs. observed \(+1.16\)), while a full-cone distance-kernel diagnostic inspired by Gray et al. (2020), but not an exact Gray/gwcosmo implementation, gives a raw \(\Delta(-2\ln\mathcal{L})=-2.40\) at matched \(H_0=68.18\text{ km s}^{-1}\text{Mpc}^{-1}\), with 45/72 events preferring TEP.

A geometry-preserving redshift-scramble null of \(-2.65\pm0.41\) leaves a residual \(+0.25\pm0.41\) (\(0.62\sigma\)), consistent with no host-association signal. The estimator uses a same-cone completeness proxy and non-host-injecting distance-kernel checks, so this result is diagnostic, not independent evidence for TEP. The companion 303-siren GWTC-6.0 cosmology analysis is treated as a model-dependent comparison rather than corroboration: its spectral-siren \(\Xi_0\) inference assumes stationary GR mass redshifting, its \(\Xi_0\sim\mathrm{LogU}(0.1,10)\) prior excludes the canonical TEP endpoint \(\Xi_0\to0\), and GR remains inside the reported credible interval. Separately, diffuse-host splitting (\(H_0 = 69.3\) vs. \(72.4\text{ km s}^{-1}\text{Mpc}^{-1}\) in luminous hosts) aligns with DELVE DR3 de-biasing, and bright sirens reach \(5\sigma\) discrimination in \(N = 25, 7, 3,\) and \(1\) events at \(z = 0.1, 0.2, 0.3,\) and \(0.5\).

Keywords: Temporal Equivalence Principle, gravitational waves, standard sirens, bi-metric propagation, binary black hole mass function, combined GWTC catalogs

Current manuscript source: [1_abstract.html](site/components/1_abstract.html).

## Key Research Questions

- Does bi-metric propagation naturally resolve the Hubble Tension?
- Can locked 2025 TEP parameters forward-predict the May 2026 GWTC-5.0 distance scale?
- Is the chronological lock immune to retroactive curve-fitting accusations?

## Directory Structure

```text
TEP-LVK/
├── data/
│   ├── raw/                 # GWOSC JSON cache, skymaps, GLADE+/NED cache products
│   └── interim/             # Pipeline intermediates
├── logs/                    # Step execution logs
├── manuscripts/             # Generated markdown (from site build)
├── results/
│   ├── outputs/             # JSON step outputs
│   └── figures/             # Manuscript figures
├── scripts/
│   ├── steps/               # Numbered analysis pipeline
│   │   └── run_all_steps.py
│   ├── core/                # TEP canonical definitions (synced from TEP repo)
│   ├── dark_siren.py        # GW host-galaxy association (LVK-specific)
│   └── utils/               # Shared utilities
├── site/
│   └── components/          # HTML source of truth for manuscript
├── README.md
├── CITATION.cff
├── VERSION.json
├── version.txt
├── zenodo.txt
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/matthewsmawfield/TEP-LVK.git
cd TEP-LVK
pip install -r requirements.txt
```

## Reproduction Pipeline

```bash
# Full pipeline (steps 00–09, 11 total; includes synthetic-injection sensitivity calibration)
python scripts/steps/run_all_steps.py

# Build manuscript from HTML components (static site + markdown)
cd site && npm ci && npm run build
# Output: F22-TEP-LVK-v0.8-Maputo.md (repo root and manuscripts/)

# Generate PDF (requires playwright: pip install playwright && playwright install chromium)
python scripts/generate_site_pdf.py --quality high --wait-time 5
# Output: site/public/docs/F22-TEP-LVK-v0.8-Maputo.pdf and repo root copy

# Deploy static site
./deploy.sh
```

## Evidence-Strengthening Hooks

The dark-siren pipeline can use deeper real redshift catalogs when local subsets
are available. To include a DESI DR1 spectroscopic subset, provide a CSV/TSV/JSON
file with RA/Dec and `Z` columns:

```bash
TEP_DESI_LOCAL_CATALOG=/path/to/desi_dr1_subset.csv python scripts/steps/step_02_independent_redshifts.py
```

Step 06 now reports host-prior ablations (`uniform`, `sky`, `distance`,
`luminosity`, `sky_distance`, `sky_luminosity`) and a posterior-sample-aware
likelihood path. Event records may include `d_L_samples_Mpc` or a
`posterior_samples_file`; otherwise the diagnostic falls back to deterministic
distance-uncertainty samples from the catalog summary.

## Citation

```bibtex
@article{tep_lvk_paper,
  title={Temporal Equivalence Principle: A Standard-Siren Test of Bi-Metric Gravitational-Wave Propagation},
  author={Smawfield, Matthew Lukin},
  year={2026},
  note={Preprint v0.8 (Maputo)},
  url={https://github.com/matthewsmawfield/TEP-LVK}
}
```

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons licenses to encourage replication. Feedback and collaboration are warmly invited.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
