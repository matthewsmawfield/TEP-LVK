#!/usr/bin/env python3
"""
TEP-LVK Step 10 — Pipeline Audit

Comprehensive audit of pipeline execution, data integrity, and
output consistency. Records system telemetry, script hashes, and
step results in a reproducibility manifest.

This follows the standard TEP audit pattern used across the series.
"""

import hashlib
import json
import subprocess
import time
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.logger import TEPLogger, set_step_logger, print_status
from scripts.steps.run_all_steps import STEPS
RESULTS_DIR = PROJECT_ROOT / "results" / "outputs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULTS_DIR / "step_10_pipeline_audit.json"

def get_git_commit(repo_path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return "unknown"

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    print_status("[STEP 10] Running pipeline audit...", "PROCESS")

    canonical_outputs = {
        f"{Path(script_name).stem}.json"
        for script_name, _ in STEPS
    }

    # Collect canonical step outputs
    step_outputs = sorted(
        p for p in RESULTS_DIR.glob("step_*.json")
        if p.name in canonical_outputs and p.name != "step_10_pipeline_audit.json"
    )
    output_manifest = []
    for out_file in step_outputs:
        if out_file.name == "pipeline_summary.json":
            continue
        output_manifest.append({
            "file": out_file.name,
            "sha256": sha256_file(out_file),
            "size_bytes": out_file.stat().st_size,
        })

    extra_outputs = sorted(
        p.name for p in RESULTS_DIR.glob("step_*.json")
        if p.name not in canonical_outputs and p.name != "pipeline_summary.json"
    )

    # When running as step_10, step_10.json hasn't been written yet and
    # step_09 hasn't run yet; exclude them from the missing check.
    # Also exclude step_01b_download_desi.json as it's optional (skipped if all events are low-z).
    expected_outputs = canonical_outputs - {
        "step_10_pipeline_audit.json",
        "step_09_generate_figures.json",
        "step_01b_download_desi.json",
    }
    missing_outputs = sorted(expected_outputs - {p.name for p in step_outputs})

    # Script integrity
    scripts_dir = PROJECT_ROOT / "scripts" / "steps"
    script_hashes = []
    for script in sorted([*scripts_dir.glob("step_*.py"), *scripts_dir.glob("o4c_*.py"), scripts_dir / "run_all_steps.py"]):
        script_hashes.append({
            "file": script.name,
            "sha256": sha256_file(script),
        })

    # System info
    try:
        uname = subprocess.run(["uname", "-a"], capture_output=True, text=True).stdout.strip()
    except Exception:
        uname = "unknown"

    overall_status = "PASS" if not missing_outputs else "FAIL"

    result = {
        "step": "10",
        "title": "Pipeline Audit",
        "status": "COMPLETE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_status": overall_status,
        "git_commit": get_git_commit(PROJECT_ROOT),
        "system": uname,
        "output_manifest": output_manifest,
        "missing_canonical_outputs": missing_outputs,
        "extra_noncanonical_outputs": extra_outputs,
        "script_hashes": script_hashes,
        "note": (
            "Research audit recording pipeline execution provenance for the "
            "canonical run_all_steps.py step list."
        ),
    }

    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)

    print_status(f"\n[STEP 10] Audit complete. Output written to {OUTPUT}", "SUCCESS")
    print_status(f"           {len(output_manifest)} step outputs verified.", "INFO")
    print_status(f"           {len(script_hashes)} script hashes recorded.", "INFO")

if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = TEPLogger("step_10_pipeline_audit", log_dir / "step_10_pipeline_audit.log")
    set_step_logger(logger)
    main()
