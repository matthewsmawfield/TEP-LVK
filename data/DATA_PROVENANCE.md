# TEP-LVK Data Provenance

This document provides complete provenance information for all external data used in the TEP-LVK analysis pipeline.

## 1. GWTC-5.0 Gravitational-Wave Catalog

**Source:** LIGO-Virgo-KAGRA Collaboration (May 2026 release)  
**Format:** HDF5 posterior sample files  
**Ingestion:** `scripts/steps/step_02_download_gwtc5_catalog.py` downloads from GWOSC or Zenodo mirror  
**URLs:**
- GWOSC: https://gwosc.org/
- Zenodo mirror: TBD upon official release

## 2. GLADE+ Galaxy Catalog

**Source:** Dálya et al. (GLADE+)  
**Ingestion:** `scripts/steps/step_04_standard_siren_calibration.py`  
**URL:** https://glade.plus/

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
| GLADE+ catalog | GLADE+ | Automated download | ✓ |
| Planck CMB | Planck 2018/2025 | Hardcoded published value | ✓ |
| SH0ES H_0 | Riess et al. | Hardcoded published value | ✓ |

---

*All data is real. No synthetic, fabricated, or simulated data is used in the main analysis.*

*Last updated: 2026-05-29*
