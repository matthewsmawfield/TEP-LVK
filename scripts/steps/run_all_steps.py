#!/usr/bin/env python3
"""
TEP-LVK: Run All Analysis Steps

This script runs the complete reproducible analysis pipeline for
Paper 21 — Bi-Metric Gravitational Wave Propagation.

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
    ("step_00_download_gwtc5_catalog.py", "Download combined GWTC catalogs (GWTC-1,2,3,5) from GWOSC"),
    ("step_01_precision_filtering.py", "Filter combined GWTC events by SNR > 12 and high confidence"),
    ("step_02_standard_siren_calibration.py", "Cross-match GW events with GLADE+ for redshift estimates"),
    ("step_03_compute_dl_gr.py", "Extract GR luminosity distances from LVK posteriors"),
    ("step_04_compute_dl_tep.py", "Apply locked TEP conformal scaling to GR distances"),
    ("step_05_hubble_diagram.py", "Construct Hubble diagram with ΛCDM, raw, and TEP-adjusted curves"),
    ("step_06_h0_reconciliation.py", "Compute H_0 from TEP-adjusted sirens and test CMB alignment"),
    ("step_07_statistical_tests.py", "Goodness-of-fit, tension metrics, and model comparison"),
    ("step_08_pipeline_audit.py", "Pipeline audit: verify execution integrity and output consistency"),
    ("step_09_generate_figures.py", "Generate manuscript figures from real pipeline outputs"),
]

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
    
    skip_indices = {int(x) for x in args.skip.split(",") if x.strip()}
    
    # Initialize master pipeline logger
    master_log = LOGS_DIR / "pipeline.log"
    master_logger = TEPLogger("TEP-LVK-pipeline", master_log, level=20)
    set_step_logger(master_logger)
    
    master_logger.process("=" * 70)
    master_logger.process("TEP-LVK PIPELINE INITIATED (Paper 21 — Cascina)")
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
    
    for idx, (step_script, description) in enumerate(STEPS):
        if idx < args.start:
            master_logger.info(f"[SKIP] {step_script} (before --start {args.start})")
            results.append({"step": step_script, "status": "skipped (start)", "index": idx})
            continue
            
        if idx in skip_indices:
            master_logger.info(f"[SKIP] {step_script} (user requested)")
            results.append({"step": step_script, "status": "skipped (user)", "index": idx})
            continue
            
        if args.resume:
            json_out = RESULTS_DIR / f"{step_script.replace('.py', '')}.json"
            if json_out.exists():
                master_logger.info(f"[RESUME] {step_script} — output exists, skipping")
                results.append({"step": step_script, "status": "skipped (resume)", "index": idx})
                continue
        
        success, detail = run_step(step_script, description, master_logger)
        results.append({"step": step_script, "status": detail, "index": idx, "success": success})
        
        if success:
            successful_steps += 1
        else:
            break
    
    summary_path = RESULTS_DIR / "pipeline_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "project": "TEP-LVK",
            "paper": 21,
            "codename": "Cascina",
            "timestamp": datetime.now().isoformat(),
            "total_steps": len(STEPS),
            "completed": successful_steps,
            "results": results,
        }, f, indent=2)
    
    master_logger.process("=" * 70)
    master_logger.process("PIPELINE COMPLETE")
    master_logger.process("=" * 70)
    master_logger.info(f"Steps completed: {successful_steps}/{len(STEPS)}")
    master_logger.info(f"Summary: {summary_path}")
    master_logger.info(f"Results saved to: {RESULTS_DIR}")
    master_logger.info(f"Figures saved to: {FIGURES_DIR}")
    master_logger.info(f"Logs saved to:    {LOGS_DIR}")

if __name__ == "__main__":
    main()
