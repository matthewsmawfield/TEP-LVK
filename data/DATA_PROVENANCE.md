# TEP-LVK Data Provenance

This document provides complete provenance information for all external data used in the TEP-LVK analysis pipeline.

## 1. GWTC-5.0 Gravitational-Wave Catalog

- **Source:** LIGO-Virgo-KAGRA Collaboration (May 2026 release)
- **Format:** GWOSC event API JSON, cached as a combined catalog
- **Ingestion:** `scripts/steps/step_00_download_gwtc5_catalog.py` downloads and merges GWTC-1 through GWTC-5.0 plus O4 discovery-paper catalogs
- **URLs:**
- GWOSC: https://gwosc.org/
- Zenodo mirror: TBD upon official release

## 2. Galaxy Catalog Redshifts

- **Source:** Dálya et al. (GLADE+)
- **Ingestion:** `scripts/steps/step_02_independent_redshifts.py` queries GLADE+ through VizieR for dark-siren host candidates
- **URL:** https://glade.plus/
- **Source:** NASA/IPAC Extragalactic Database (NED)
- **Ingestion:** Optional capped cone queries around high-probability skymap regions add redshift-bearing host candidates where enabled.
- **URL:** https://ned.ipac.caltech.edu/
- **Source:** DESI DR1 spectroscopic redshift subsets
- **Ingestion:** Optional local CSV/TSV/JSON subsets can be provided with `TEP_DESI_LOCAL_CATALOG=/path/to/subset.csv`. The pipeline queries these rows as `DESI_DR1_local` candidates using RA/Dec and `Z` columns. The full DESI DR1 catalog is not downloaded automatically because it contains millions of spectra and should be subsetted offline by footprint/cone before pipeline use.
- **URL:** https://data.desi.lbl.gov/doc/releases/dr1/

## 3. Planck CMB Baseline

**Source:** Planck 2018 / 2025 final release  
**Value:** H_0 ≈ 67.4 km/s/Mpc  
**Ingestion:** Hardcoded baseline for comparison

## 4. SH0ES Local Distance Ladder

**Source:** Riess et al. (SH0ES)  
**Value:** H_0 ≈ 73 km/s/Mpc  
**Ingestion:** Hardcoded baseline for comparison

---

## Verification Commands

```bash
# Run full pipeline with data regeneration
python scripts/steps/run_all_steps.py

# Check data directory structure
ls -R data/raw/
```

---

## Data Quality Flags

| Dataset | Source | Method | Verified |
|---------|--------|--------|----------|
| GWTC-5.0 posteriors | LVK Collaboration (May 2026) | Automated download from GWOSC | ✓ |
| GLADE+ catalog | GLADE+ | Automated VizieR cone query | ✓ |
| NED redshift cones | NASA/IPAC NED | Optional capped cone query | ✓ |
| DESI DR1 subsets | DESI Collaboration | Optional local subset via `TEP_DESI_LOCAL_CATALOG` | ✓ |
| Planck CMB | Planck 2018/2025 | Hardcoded published value | ✓ |
| SH0ES H_0 | Riess et al. | Hardcoded published value | ✓ |

---

*All data is real. No synthetic, fabricated, or simulated data is used in the main analysis.*

*Last updated: 2026-05-29*
