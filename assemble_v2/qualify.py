"""Check full original network inputs before scheduling expensive Y scans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from assemble import (FEATURE_OPTIONS, atomic_json, observation_comparison,
                      read_record)
from rlc_features import COMPONENTS, QUANTITIES, extract_features, virtual_features


def qualify(base, spec_path):
    base = base.resolve()
    root = base / 'v2'
    spec_path = spec_path.resolve(strict=True)
    if not spec_path.is_relative_to((root / 'results' / 'qualification').resolve()):
        raise ValueError('Qualification spec escapes v2 results')
    spec = json.loads(spec_path.read_text(encoding='utf-8-sig'))
    protocol = json.loads((root / 'code' / 'data' / 'protocol.json').read_text(encoding='utf-8-sig'))
    nominal, obs = protocol['nominal'], protocol['observation']
    result = dict(schema='hwc_v2_network_input_gate_v1', state_id=spec['state_id'],
                  passed=False, reason='', sources=[])
    try:
        traces = []
        for step, path in enumerate(spec['observation_paths'], 1):
            record, source = read_record(path, root / 'results' / 'raw',
                                         spec['state_id'], 'observation', step,
                                         obs['Ts'][step - 1])
            if 'supply_outcome' in record or 'label_waveforms' in record:
                raise ValueError('Labelled supply trace is not an X input')
            for part in COMPONENTS:
                if not np.isclose(record['parameters'][part], spec['parameters'][part],
                                  rtol=1e-12, atol=1e-14):
                    raise ValueError('Observation parameters differ from planned state')
            traces.append({name: record[name] for name in ('time', *QUANTITIES)})
            result['sources'].append(source)
        if not observation_comparison(traces[0], traces[1], nominal, obs):
            raise ValueError('Observation timestep comparison failed')
        known = {**nominal, **{k: spec['parameters'][k]
                               for k in ('P1', 'P2', 'Imax1', 'Imax2')}}
        q, m, diagnostic = extract_features(traces[1], known, obs, FEATURE_OPTIONS)
        vq, vm, mask = virtual_features(traces[1], known, obs,
                                        FEATURE_OPTIONS, diagnostic)
        expected = ((q, (13, 10)), (m, (9, 6)), (vq, (6, 13, 10)),
                    (vm, (6, 9, 6)), (mask, (6,)))
        if any(a.shape != shape or not np.isfinite(a).all()
               for a, shape in expected):
            raise ValueError('Network graph input shape or finite check failed')
        result['passed'] = True
        result['reason'] = 'same_feature_code_as_original_24'
    except (ValueError, KeyError, TypeError, IndexError, FloatingPointError,
            np.linalg.LinAlgError) as error:
        result['reason'] = str(error)
    output = root / 'results' / 'qualification_results' / (spec['state_id'] + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = qualify(args.base, args.spec)
        print(json.dumps(result, ensure_ascii=False))
    except Exception as error:
        print(f'Input qualification code error: {error}', file=sys.stderr)
        sys.exit(2)
