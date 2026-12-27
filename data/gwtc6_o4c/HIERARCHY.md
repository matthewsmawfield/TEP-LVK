# O4c hierarchical comparison

Run from the TEP-LVK root. Step 10d records hashes of reduced inputs and event-level results. The windows.json file sets identical GPS intervals for injections and observations.

    python scripts/steps/step_10d_o4c_hierarchy.py
    python -m pytest -q

For a fresh reduction, install the packages in requirements-population.txt in the project environment. Run scripts/steps/o4c_posteriors.py to extract up to 1,536 joint samples per event by HTTP byte range from [LVK PE](https://zenodo.org/records/24406113). The script resumes at event level. Obtain mixture-real_o3_o4a_o4bc-polar_spins_20260902012458UTC.hdf from [LVK search sensitivity](https://zenodo.org/records/22286569), then run scripts/steps/o4c_injections.py with its file path for a full MD5-checked reduction. The working run uses contiguous time-ordered records from before the selected interval to the file end. The selection manifest records the range hash. Container hashes can differ from a full-file reduction.

The likelihood follows the search release mixture weighting prescription. See [Essick 2025](https://arxiv.org/abs/2508.10638). Marginal log likelihoods, best-grid scores and leave-one-out predictive log scores are differences from stationary GR. The latter integrate over the grid after removing each event including one factor of the selection normalization. The identity control tests the mass mapping at one third under the common rate measure. The fixed_rate comparison sets the additional rate exponent to zero. These quantities are distinct from frequentist tail probabilities.

## Step 10e native-population extension

    python scripts/steps/step_10e_o4c_native.py
    python scripts/steps/step_10e_validation.py
    python -m pytest tests/test_o4c_native.py -q

Step 10e reuses the identical posterior samples, injections, intervals and count-conditioned structure, replacing the phenomenological rate factor with the physically computed population: matter proper-time delay-convolved merger rates, the Paper 6 environmental tracking distribution, spin-separated formation channels and TEP-native volume conversion. Event spin magnitudes are extracted sample-aligned by scripts/steps/o4c_spin_extraction.py into hierarchy/spin/ (67 events, hash-locked by spin_manifest.json; --verify re-checks every file); injection spin magnitudes are reduced to spin_injections.npz. The validation script recomputes the environmental scan, depth-matched control, channel mixture and mock injection-recovery battery into results/outputs/step_10e_validation.json. All computations require the project virtual environment (.venv/bin/python); the system Homebrew Python 3.14 paired with numpy 2.1.3 silently corrupts array memory inside function bodies and must not be used.
