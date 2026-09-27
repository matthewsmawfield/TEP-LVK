# Temporal Equivalence Principle: A Standard-Siren Test of Bi-Metric Gravitational-Wave Propagation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20572696.svg)](https://doi.org/10.5281/zenodo.20572696)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)


## Abstract

Standard ΛCDM assumes that gravitational waves and electromagnetic radiation propagate through the same effective distance-redshift relation. The Temporal Equivalence Principle (TEP) relaxes this assumption, predicting a conformal scaling factor A(z) that modifies gravitational-wave luminosity distances relative to matter-frame observations. This paper tests that prediction using combined GWTC catalogs (GWTC-1 through GWTC-5.0, plus O4 Discovery Papers), bright-siren spectroscopy, and GLADE+/GraceDB dark-siren host association. The Naivasha lab-sector model uses A(z) = exp(βφ₀(1+z)ⁿ) with β = −1 and φ₀ = −0.013 (dimensionless, φ₀ = φ/M_Pl), so A(z) rises above unity with growing redshift-dependent amplitude. With corrected per-event distance uncertainties and hierarchical Bayesian host marginalization, the pipeline identifies 51 events with truly independent host-galaxy redshifts (50 from GLADE+/DESI plus the bright siren GW170817) and 56 events with GWOSC-catalog fallback redshifts. The primary analysis excludes fallback redshifts to avoid ΛCDM circularity: the independent-only sample gives ΛCDM H₀ = 59.8 km/s/Mpc and lab-fixed TEP H₀ = 60.8 km/s/Mpc (Δχ² = −0.13, |ΔBIC| < 2). A secondary full-sample diagnostic (107 events, including fallback redshifts) gives ΛCDM H₀ = 64.6 km/s/Mpc and TEP H₀ = 65.8 km/s/Mpc (Δχ² = −0.16). The joint MCMC fit to (H₀, φ₀, n, β) with 64 walkers × 10000 steps gives posterior mean H₀ = 61.8 ± 6.7 km/s/Mpc, φ₀ = −0.025 ± 0.014, n = 1.49 ± 0.86, β = 1.15 ± 2.62; the lab-calibrated values (φ₀ = −0.013, n = 1.0, β = −1.0) are consistent within 1σ. The corresponding ΔBIC = −13.3 favors ΛCDM because the TEP joint model adds three parameters for only modest χ² improvement. The direct H₀ fit shows a marginal +1.0 km/s/Mpc upward shift in the bi-metric direction, but the redshift-dependent matched-filter residual test yields a structure opposite to the lab-fixed TEP prediction, and the χ² comparison is statistically neutral. The current sample is underpowered to resolve the predicted redshift-dependent signature.

**Author:** Matthew Lukin Smawfield
**Version:** v0.1 (Maputo)
**First published:** 6 June 2026 · **Last updated:** 13 September 2026
**Status:** Preprint
**DOI:** [10.5281/zenodo.20572696](https://doi.org/10.5281/zenodo.20572696)
**Website:** [https://mlsmawfield.com/tep/lvk](https://mlsmawfield.com/tep/lvk)
**Paper Series:** TEP Series: Paper 22 (Bi-Metric GW Propagation)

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
# Output: 22-TEP-LVK-v0.1-Maputo.md (repo root and manuscripts/)

# Generate PDF (requires playwright: pip install playwright && playwright install chromium)
python scripts/generate_site_pdf.py --quality high --wait-time 5
# Output: site/public/docs/22-TEP-LVK-v0.1-Maputo.pdf and repo root copy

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
  note={Preprint v0.1 (Maputo)},
  url={https://github.com/matthewsmawfield/TEP-LVK}
}
```

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons licenses to encourage replication. Feedback and collaboration are warmly invited.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)