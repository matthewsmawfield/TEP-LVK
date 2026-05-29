# Data Directory

## Structure

```
data/
├── raw/         # Real data downloaded from primary sources
│   └── gwtc5/      # GWTC-5.0 HDF5 posterior sample files
├── interim/     # Pipeline intermediates (generated, not versioned)
└── external/    # Any additional external reference data
```

## Provenance

See `DATA_PROVENANCE.md` for full provenance of all datasets.

## Policy

- All raw data must be downloaded from authentic primary sources (GWOSC, Zenodo).
- No synthetic, fabricated, or simulated data may be placed in `raw/`.
- Interim files in `interim/` must be reproducible by running the pipeline.
