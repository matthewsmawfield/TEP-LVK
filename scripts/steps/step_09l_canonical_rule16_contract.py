"""Check the canonical distance/mass interface using existing cached metadata.

This deliberately performs no cosmological or population inference. A joint
likelihood must use independently measured redshifts/galaxy data, source-mass
transforms, the selection function, and the same coupled-action waveform.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = PROJECT_ROOT.parent / 'TEP' / 'tep-rules.md'
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.utils.canonical_radiation import (
    MODEL_ID, event_identity, redshift_provenance, siren_distance_ratio,
    gr_detector_frame_mass, gr_reported_source_mass,
    matter_distance_from_gr_siren_distance,
)


def main():
    source = PROJECT_ROOT/'results/outputs/step_03_compute_dl_gr.json'
    payload = source.read_bytes()
    catalog = json.loads(payload)
    rows = []
    for event in catalog['events']:
        z, distance = event.get('redshift'), event.get('d_L_Mpc')
        if z is None or distance is None:
            continue
        rows.append({
            'event_name': event_identity(event), 'redshift': z,
            'redshift_source': event.get('redshift_source'),
            'redshift_provenance': redshift_provenance(event),
            'Xi': float(siren_distance_ratio(z)),
            'gr_detector_mass_over_matter_mass': float(gr_detector_frame_mass(1., z)),
            'gr_reported_source_mass_over_matter_mass': float(gr_reported_source_mass(1., z)),
            'conditional_matter_distance_Mpc': float(matter_distance_from_gr_siren_distance(distance,z)),
        })
    assert len({r['event_name'] for r in rows}) == len(rows), 'Duplicate event identities'
    result = {
        'model_id': MODEL_ID,
        'status': 'CONTRACT_CHECK_ONLY_NOT_A_LIKELIHOOD',
        'source_path': str(source.relative_to(PROJECT_ROOT)),
        'source_sha256': hashlib.sha256(payload).hexdigest(),
        'rules_path': str(RULES_PATH.relative_to(PROJECT_ROOT.parent)),
        'rules_sha256': hashlib.sha256(RULES_PATH.read_bytes()).hexdigest(),
        'source_scope': 'Cached point redshifts retained only to check transforms; circular catalog redshifts must not enter independent inference. Host-catalog posteriors require joint distance/redshift reanalysis.',
        'counts_by_redshift_provenance': dict(Counter(r['redshift_provenance'] for r in rows)),
        'n_events': len(rows),
        'events': rows,
        'next_likelihood_requirements': [
            'Independent bright-siren redshifts or raw galaxy candidate redshifts with completeness and sky weights',
            'Joint GW distance and detector-mass posteriors with original priors removed once',
            'Rule 16 matter-mass map and selection normalization from the same population model',
            'Coupled-action waveform, polarizations and binary energy-loss consistency',
        ],
    }
    output = PROJECT_ROOT/'results/outputs/step_09l_canonical_rule16_contract.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'model_id':MODEL_ID,'n_events':len(rows),
                      'counts':result['counts_by_redshift_provenance']},indent=2))


if __name__ == '__main__':
    main()
