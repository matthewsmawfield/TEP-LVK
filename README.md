# Bi-Metric Gravitational Wave Propagation: Out-of-Sample Constraints from the GWTC-5.0 Catalog

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Matthew Lukin Smawfield  
**Version:** v0.1 (Cascina)  
**First published:** 29 May 2026  
**Status:** Preprint (Open for Collaboration)  
**Website:** [https://matthewsmawfield.github.io/TEP-LVK/](https://matthewsmawfield.github.io/TEP-LVK/)  
**Paper Series:** TEP Series: Paper 21 (Cosmological Scaling)

## Abstract

The May 2026 release of the LVK GWTC-5.0 catalog introduces highly precise gravitational-wave observations that serve as direct, independent cosmological distance indicators. The ongoing 5σ Hubble Tension between local distance ladder measurements (H_0 ≈ 73 km/s/Mpc) and early-universe CMB data (H_0 ≈ 67.4 km/s/Mpc) remains unresolved within standard ΛCDM cosmology. Under the Temporal Equivalence Principle (TEP), gravitational waves travel along the unscaled Einstein metric while electromagnetic emissions and atomic clocks couple to the disformally scaled matter metric. Applying the locked 2025 TEP conformal scaling factors to the GWTC-5.0 dataset systematically shifts inferred luminosity distances, natively reconciling the local and high-redshift H_0 calculations without invoking dark energy.

## Key Research Questions

- Does bi-metric propagation naturally resolve the Hubble Tension?
- Can locked 2025 TEP parameters forward-predict the May 2026 GWTC-5.0 distance scale?
- Is the chronological lock immune to retroactive curve-fitting accusations?

## Directory Structure

```text
TEP-LVK/
├── data/
│   ├── raw/                 # GWTC-5.0 HDF5 posterior samples, GLADE+ catalog
│   └── interim/             # Pipeline intermediates
├── logs/                    # Step execution logs
├── manuscripts/             # Generated markdown (from site build)
├── results/
│   ├── outputs/             # JSON step outputs
│   └── figures/             # Manuscript figures
├── scripts/
│   ├── steps/               # Numbered analysis pipeline
│   │   └── run_all_steps.py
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
# Full pipeline (steps 00–11, 12 total)
python scripts/steps/run_all_steps.py

# Build manuscript from HTML components (static site + markdown)
cd site && npm ci && npm run build
# Output: 21-TEP-LVK-v0.1-Cascina.md (repo root and manuscripts/)

# Generate PDF (requires playwright: pip install playwright && playwright install chromium)
python scripts/generate_site_pdf.py --quality high --wait-time 5
# Output: site/public/docs/21-TEP-LVK-v0.1-Cascina.pdf and repo root copy

# Deploy static site
./deploy.sh
```

## Citation

```bibtex
@article{tep_lvk_paper,
  title={Bi-Metric Gravitational Wave Propagation: Out-of-Sample Constraints from the GWTC-5.0 Catalog},
  author={Smawfield, Matthew Lukin},
  year={2026},
  note={Preprint v0.1 (Cascina)},
  url={https://github.com/matthewsmawfield/TEP-LVK}
}
```

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons licenses to encourage replication. Feedback and collaboration are warmly invited.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)
