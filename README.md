# Temporal Equivalence Principle: A Standard-Siren Test of Bi-Metric Gravitational-Wave Propagation

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)


## Abstract

Abstract Standard ΛCDM assumes that gravitational waves and electromagnetic radiation propagate through the same effective distance-redshift relation. The Temporal Equivalence Principle (TEP) relaxes this assumption, predicting a conformal scaling factor A ( z ) that modifies gravitational-wave luminosity distances relative to matter-frame observations. This paper tests that prediction using combined GWTC catalogs (GWTC-1 through GWTC-5.0, plus O4 Discovery Papers), bright-siren spectroscopy, and GLADE+/GraceDB dark-siren host association. The locked lab-scale model uses A ( z ) = exp( β φ 0 (1+ z ) n ) with β = &minus;1 and φ 0 = &minus;0.013, so A ( z ) rises above unity with growing redshift-dependent amplitude. With corrected per-event distance uncertainties and hierarchical Bayesian host marginalization, the pipeline identifies 23 events with truly independent GLADE+ host-galaxy redshifts and 59 events with GWOSC-catalog fallback redshifts (one bright siren, GW170817). The ΛCDM best-fit gives H 0 = 63.2 km/s/Mpc and the lab-fixed TEP best-fit gives H 0 = 64.2 km/s/Mpc (Δ&chi;&sup2; = &minus;0.14, |ΔBIC| &lt; 2), both below the Planck CMB value (67.4 km/s/Mpc) and the SH0ES local-ladder value (73 km/s/Mpc). The joint MCMC fit to ( H 0 , φ 0 , n , β ) with 32 walkers &times; 2000 steps gives posterior mean H 0 = 61.1 &pm; 6.6, φ 0 = &minus;0.025 &pm; 0.014, n = 1.50 &pm; 0.85, β = 1.02 &pm; 2.63; the lab-calibrated values ( φ 0 = &minus;0.013, n = 1.0, β = &minus;1.0) are consistent with these intervals within 1 σ . The corresponding ΔBIC = &minus;12.8 favors ΛCDM because the TEP joint model adds three parameters for only Δ&chi;&sup2; &approx; +0.4 improvement over the current sample size. Robustness diagnostics, adversarial controls, host-prior ablation, and synthetic injection tests confirm the analysis is stable, but the current sample does not yet provide decisive evidence for TEP over ΛCDM.

**Author:** Matthew Lukin Smawfield
**Version:** v0.1 (Harare)
**First published:** 29 May 2026
**Status:** In Development
**Website:** [https://mlsmawfield.com/tep/lvk](https://mlsmawfield.com/tep/lvk)
**Paper Series:** TEP Series: Paper 22 (Bi-Metric GW Propagation)

## Abstract

The May 2026 release of the LVK GWTC-5.0 catalog expands the public gravitational-wave standard-siren sample. The ongoing Hubble Tension between local distance ladder measurements (H_0 ≈ 73 km/s/Mpc) and early-universe CMB data (H_0 ≈ 67.4 km/s/Mpc) remains unresolved within standard ΛCDM cosmology. Under the Temporal Equivalence Principle (TEP), gravitational waves and matter-frame electromagnetic observations need not share a single effective distance-redshift mapping. This repository tests the locked 2025 TEP conformal scaling against combined GWTC catalogs using independent bright-siren redshifts and merged GLADE+/NED/GraceDB dark-siren host association.

Current corrected result: with event-level GW distance uncertainties propagated and the H_0 fit restricted to 9 candidate-quality host associations from 39 independent-redshift events, the single-host fit gives ΛCDM H_0 = 76.2 km/s/Mpc and lab-fixed TEP H_0 = 77.4 km/s/Mpc. The lab-fixed endpoint-only model gives a tiny fit-statistic improvement (Δχ² = ΔBIC = +0.010), but it shifts H_0 farther from both SH0ES and Planck under the current β = -1 convention because the GW-only best fits already sit above both external baselines. Bootstrap resampling gives TEP lower χ² in 70.9% of resamples; leave-one-out tests give TEP lower χ² in 88.9% of omissions. The redshift split is mixed and very small (low z Δχ² = -0.0009, high z Δχ² = +0.0001), so the present candidate subset is not yet resolving the predicted redshift-growth signature. A bound-sensitivity audit shows the joint TEP fit remains constrained by the current φ_0/n bounds: endpoint-only current bounds give Δχ² = +0.085, while the TEP-C0 Jordan-frame distance integral gives Δχ² = +0.081. The host-marginalized dark-siren diagnostic now evaluates both endpoint TEP and TEP-C0; the sky-prior retained-host likelihood gives Δ(-2 ln L) = +0.026 for endpoint TEP and +0.024 for TEP-C0, with all six retained-host priors directionally favoring TEP. This is an internally reproducible sensitivity diagnostic, not a detection or Hubble-tension resolution.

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
# Output: 22-TEP-LVK-v0.1-Harare.md (repo root and manuscripts/)

# Generate PDF (requires playwright: pip install playwright && playwright install chromium)
python scripts/generate_site_pdf.py --quality high --wait-time 5
# Output: site/public/docs/22-TEP-LVK-v0.1-Harare.pdf and repo root copy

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
  note={Preprint v0.1 (Harare)},
  url={https://github.com/matthewsmawfield/TEP-LVK}
}
```

---

## Open Science Statement

These are working preprints shared in the spirit of open science—all manuscripts, analysis code, and data products are openly available under Creative Commons licenses to encourage replication. Feedback and collaboration are warmly invited.

---

**Contact:** matthew@mlsmawfield.com  
**ORCID:** [0009-0003-8219-3159](https://orcid.org/0009-0003-8219-3159)