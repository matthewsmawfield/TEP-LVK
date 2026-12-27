#!/usr/bin/env python3
"""
TEP-LVK: Run All Analysis Steps

This script runs the complete reproducible analysis pipeline for
Paper 22 — Bi-Metric Gravitational Wave Propagation.

All data downloads are authentic and verifiable against primary sources.
No synthetic, fabricated, or simulated data is used in the main analysis.

Usage:
    python scripts/steps/run_all_steps.py
    python scripts/steps/run_all_steps.py --resume
    python scripts/steps/run_all_steps.py --start 5
    python scripts/steps/run_all_steps.py --skip 2,7
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STEPS_DIR = PROJECT_ROOT / "scripts" / "steps"
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger

STEPS = [
    ("step_00_download_gwtc5_catalog.py", "Download combined GWTC catalogs (GWTC-1 through GWTC-5.0 + GWTC-4.0/4.1 + O4 Discovery Papers) from GWOSC"),
    ("step_00e_download_gwtc6_cosmo.py", "Download/verify the public GWTC-6 cosmology posterior archive and spin-marginalized injection file (Zenodo 24369472)"),
    ("step_01_precision_filtering.py", "Filter combined GWTC events by SNR > 12 and high confidence"),
    ("step_01b_download_desi.py", "Download DESI DR1 zcatalog monoliths and build the nside=64-indexed galaxy cache (optional, ~20 GB download)"),
    ("step_02_independent_redshifts.py", "Build independent-redshift dataset (bright sirens + GLADE+/DESI DR1 dark sirens)"),
    ("step_02b_host_association_systematics.py", "Quantify dark-siren host-association systematics: cone coverage, misassociation bound, and A(z) concordance-bias injection"),
    ("step_02c_desi_supplement.py", "Merge DESI DR1 spectroscopic candidates into stored dark-siren host pools and rebuild posteriors (requires step_01b cache)"),
    ("step_03_compute_dl_gr.py", "Extract GR luminosity distances from LVK posteriors"),
    ("step_04_compute_dl_tep.py", "Compute locked TEP conformal scaling and matter-frame corrected distances"),
    ("step_04b_metric_direction_audit.py", "Audit A(z) vs 1/A(z), model-side vs data-side transformation conventions"),
    ("step_05_hubble_diagram.py", "Construct Hubble diagram data with ΛCDM, raw, and TEP-corrected distances"),
    ("step_06_h0_reconciliation.py", "Secondary analysis: fit H_0 from full sample including fallback redshifts"),
    ("step_06b_h0_reconciliation_independent.py", "Primary analysis: fit H_0 from independent-only redshifts (no circularity)"),
    ("step_07_statistical_tests.py", "Goodness-of-fit, tension metrics, and model comparison for both analyses"),
    ("step_07b_tep_matched_filter.py", "Primary discovery statistic: TEP-template residual projection and wrong-sign test"),
    ("step_07c_independent_only_mcmc.py", "Primary independent-only joint MCMC with posterior gamma projection"),
    ("step_07d_fallback_only_control.py", "Fallback-only control MCMC (circular redshifts should suppress signal)"),
    ("step_07f_per_galaxy_likelihood.py", "Per-galaxy hypothesis-consistent siren likelihood: amplitude scan + shuffle calibration, no circular host selection"),
    ("step_08_synthetic_injections.py", "Synthetic injection test: recovery and false-positive calibration"),
    ("step_08e_event_jackknife_influence.py", "Event jackknife: leave-one-out, redshift cuts, and precision cuts"),
    ("step_09_generate_figures.py", "Generate manuscript figures from real pipeline outputs"),
    ("step_09m_mass_map.py", "Canonical Rule-16 mass-map population consistency diagnostic (catalog-free)"),
    ("step_09n_mass_population.py", "Two-sided mass-population likelihood test: GR vs TEP bookkeeping with empirical selection envelope"),
    ("step_09o_negative_k_injection.py", "Negative-k GR-truth injection challenge (issue #26): k=-1,-2,-3 false-positive rates + joint m2>=5/m2>=8 cross-cut + TEP-truth recovery"),
    ("step_09r_kernel_consistent_rerank.py", "Kernel-consistent from-scratch host re-ranking over full pre-truncation cones (no LCDM-rank truncation) with scrambled-pairing noise null"),
    ("step_09s_marginal_likelihood_dark_sirens.py", "Full-cone distance-kernel diagnostic inspired by Gray et al. (2020), with full-sky Monte Carlo marginalization, empirical completeness, geometry-preserving redshift-scramble null, and GR/TEP injection calibration (not an exact Gray/gwcosmo reproduction)"),
    ("step_10_gwtc6_o4c_and_303siren.py", "Out-of-sample GWTC-6.0 O4c BBH population evaluation and model-dependence audit of the LVK 303-siren spectral-siren Xi_0 inference"),
    ("step_10b_o4c_hard_cut.py", "O4c hard-cut sensitivity for secondary and chirp mass"),
    ("step_10c_gwtc6_spectral_siren_data_audit.py", "Verified GWTC-6 spectral-siren data-release audit: checksum provenance, injection structure, independent Xi0 posterior reproduction, and prior-sensitivity boundary"),
    ("step_10d_o4c_hierarchy.py", "O4c joint posterior and GPS-matched search-injection comparison"),
    ("step_10e_o4c_native.py", "O4c native-population comparison: environmental tracking distribution, proper-time delay-convolved merger rates, spin-separated channels"),
    ("step_10e_validation.py", "Validate the native O4c environmental comparison, volume controls and mock recovery"),
    ("step_10_pipeline_audit.py", "Pipeline audit: verify execution integrity and output consistency"),
]


def parse_skip_indices(skip_arg, total_steps):
    """Parse and validate comma-separated step indices for --skip."""
    skip_indices = set()
    if not skip_arg:
        return skip_indices

    for raw in skip_arg.split(","):
        item = raw.strip()
        if not item:
            continue
        try:
            idx = int(item)
        except ValueError as exc:
            raise ValueError(f"Invalid --skip index '{item}': expected an integer") from exc
        if idx < 0 or idx >= total_steps:
            raise ValueError(
                f"Invalid --skip index {idx}: expected 0 through {total_steps - 1}"
            )
        skip_indices.add(idx)

    return skip_indices


def run_step(step_script, description, master_logger):
    """Run a single python script step and stream its output to console and log file."""
    script_path = STEPS_DIR / step_script
    log_path = LOGS_DIR / f"{step_script.replace('.py', '')}.log"
    
    if not script_path.exists():
        master_logger.error(f"Script not found: {script_path}")
        return False, "missing"
    
    master_logger.info(f"{'='*70}")
    master_logger.info(f"RUNNING: {step_script}")
    master_logger.info(f"DESC:   {description}")
    master_logger.info(f"LOG:    {log_path}")
    master_logger.info(f"{'='*70}")
    
    start_time = datetime.now()
    try:
        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                sys.stdout.write(line)
                log_file.write(line)
                
            process.wait()
            
        elapsed = (datetime.now() - start_time).total_seconds()
        if process.returncode != 0:
            master_logger.error(f"Pipeline stopped at {step_script} due to error. See {log_path}")
            return False, f"failed ({elapsed:.1f}s)"
            
        master_logger.success(f"Completed {step_script} in {elapsed:.1f}s")
        return True, f"ok ({elapsed:.1f}s)"
    except Exception as e:
        master_logger.error(f"Failed to execute {step_script}: {e}")
        return False, f"exception: {e}"

def main():
    parser = argparse.ArgumentParser(description="TEP-LVK Analysis Pipeline")
    parser.add_argument("--resume", action="store_true", help="Skip steps whose JSON output already exists")
    parser.add_argument("--start", type=int, default=0, help="Start from step index (0-based)")
    parser.add_argument("--skip", type=str, default="", help="Comma-separated step indices to skip")
    args = parser.parse_args()

    if args.start < 0 or args.start >= len(STEPS):
        parser.error(f"--start must be between 0 and {len(STEPS) - 1}")

    try:
        skip_indices = parse_skip_indices(args.skip, len(STEPS))
    except ValueError as exc:
        parser.error(str(exc))
    
    # Initialize master pipeline logger
    master_log = LOGS_DIR / "pipeline.log"
    master_logger = TEPLogger("TEP-LVK-pipeline", master_log, level=20)
    set_step_logger(master_logger)
    
    master_logger.process("=" * 70)
    master_logger.process("TEP-LVK PIPELINE INITIATED (Paper 22 — Maputo)")
    master_logger.process("=" * 70)
    master_logger.info(f"Total steps: {len(STEPS)}")
    master_logger.info(f"Results dir: {RESULTS_DIR}")
    master_logger.info(f"Figures dir: {FIGURES_DIR}")
    master_logger.info(f"Logs dir:    {LOGS_DIR}")
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    results = []
    successful_steps = 0
    completed_or_skipped_steps = 0
    
    for idx, (step_script, description) in enumerate(STEPS):
        if idx < args.start:
            master_logger.info(f"[SKIP] {step_script} (before --start {args.start})")
            results.append({"step": step_script, "status": "skipped (start)", "index": idx, "success": True})
            completed_or_skipped_steps += 1
            continue
            
        if idx in skip_indices:
            master_logger.info(f"[SKIP] {step_script} (user requested)")
            results.append({"step": step_script, "status": "skipped (user)", "index": idx, "success": True})
            completed_or_skipped_steps += 1
            continue
            
        if args.resume:
            json_out = RESULTS_DIR / f"{step_script.replace('.py', '')}.json"
            if json_out.exists():
                master_logger.info(f"[RESUME] {step_script} — output exists, skipping")
                results.append({"step": step_script, "status": "skipped (resume)", "index": idx, "success": True})
                completed_or_skipped_steps += 1
                continue
        
        success, detail = run_step(step_script, description, master_logger)
        results.append({"step": step_script, "status": detail, "index": idx, "success": success})
        
        if success:
            successful_steps += 1
            completed_or_skipped_steps += 1
        else:
            break
    
    summary_path = RESULTS_DIR / "pipeline_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "project": "TEP-LVK",
            "paper": 22,
            "codename": "Maputo",
            "timestamp": datetime.now().isoformat(),
            "total_steps": len(STEPS),
            "completed": completed_or_skipped_steps,
            "executed_successfully": successful_steps,
            "results": results,
        }, f, indent=2)
    
    master_logger.process("=" * 70)
    master_logger.process("PIPELINE COMPLETE")
    master_logger.process("=" * 70)
    master_logger.info(f"Steps completed/skipped successfully: {completed_or_skipped_steps}/{len(STEPS)}")
    master_logger.info(f"Steps executed in this run: {successful_steps}")
    master_logger.info(f"Summary: {summary_path}")
    master_logger.info(f"Results saved to: {RESULTS_DIR}")
    master_logger.info(f"Figures saved to: {FIGURES_DIR}")
    master_logger.info(f"Logs saved to:    {LOGS_DIR}")

if __name__ == "__main__":
    main()
