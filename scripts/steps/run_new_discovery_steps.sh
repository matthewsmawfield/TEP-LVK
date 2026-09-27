#!/bin/bash
set -e
cd "/Users/matthewsmawfield/www/Temporal Equivalence Principle/TEP-LVK"
mkdir -p logs

echo "=== Step 04b: Metric Direction Audit ==="
python scripts/steps/step_04b_metric_direction_audit.py 2>&1 | tee logs/step_04b_metric_direction_audit.log
echo ""

echo "=== Step 07b: TEP Matched Filter ==="
python scripts/steps/step_07b_tep_matched_filter.py 2>&1 | tee logs/step_07b_tep_matched_filter.log
echo ""

echo "=== Step 07c: Independent-Only MCMC ==="
python scripts/steps/step_07c_independent_only_mcmc.py 2>&1 | tee logs/step_07c_independent_only_mcmc.log
echo ""

echo "=== Step 07d: Fallback-Only Control ==="
python scripts/steps/step_07d_fallback_only_control.py 2>&1 | tee logs/step_07d_fallback_only_control.log
echo ""

echo "=== Step 08e: Event Jackknife ==="
python scripts/steps/step_08e_event_jackknife_influence.py 2>&1 | tee logs/step_08e_event_jackknife_influence.log
echo ""

echo "=== All new discovery steps completed ==="
echo ""
echo "=== New output files ==="
ls -la results/outputs/step_04b_* results/outputs/step_07b_* results/outputs/step_07c_* results/outputs/step_07d_* results/outputs/step_08e_* 2>/dev/null || true
echo ""
echo "=== New log files ==="
ls -la logs/step_04b_* logs/step_07b_* logs/step_07c_* logs/step_07d_* logs/step_08e_* 2>/dev/null || true
echo ""
echo "=== Quick result summaries ==="
for f in results/outputs/step_04b_metric_direction_audit.json results/outputs/step_07b_tep_matched_filter.json results/outputs/step_07c_independent_only_mcmc.json results/outputs/step_07d_fallback_only_control.json results/outputs/step_08e_event_jackknife_influence.json; do
    if [ -f "$f" ]; then
        echo "--- $(basename $f) ---"
        python -c "import json; d=json.load(open('$f')); print(json.dumps({k:v for k,v in d.items() if k not in ('events','event_names','z_arr','r_arr','t_arr','flat_samples_file')}, indent=2))"
        echo ""
    else
        echo "MISSING: $f"
    fi
done
