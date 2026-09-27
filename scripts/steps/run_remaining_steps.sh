#!/bin/bash
set -e
cd "/Users/matthewsmawfield/www/Temporal Equivalence Principle/TEP-LVK"
mkdir -p logs

echo "=== Step 07c: Independent-Only MCMC ==="
python scripts/steps/step_07c_independent_only_mcmc.py 2>&1 | tee logs/step_07c_independent_only_mcmc.log
echo ""

echo "=== Step 07d: Fallback-Only Control ==="
python scripts/steps/step_07d_fallback_only_control.py 2>&1 | tee logs/step_07d_fallback_only_control.log
echo ""

echo "=== Step 08e: Event Jackknife ==="
python scripts/steps/step_08e_event_jackknife_influence.py 2>&1 | tee logs/step_08e_event_jackknife_influence.log
echo ""

echo "=== All remaining steps completed ==="
echo ""
echo "=== Result summaries ==="
for f in results/outputs/step_07c_independent_only_mcmc.json results/outputs/step_07d_fallback_only_control.json results/outputs/step_08e_event_jackknife_influence.json; do
    if [ -f "$f" ]; then
        echo "--- $(basename $f) ---"
        python -c "import json; d=json.load(open('$f')); print(json.dumps({k:v for k,v in d.items() if k not in ('events','event_names','z_arr','r_arr','t_arr','flat_samples_file','variants','leave_one_out')}, indent=2))"
        echo ""
    else
        echo "MISSING: $f"
    fi
done
