"""Compare one and two independent MATLAB workers without touching production."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np
from scipy.io import loadmat

from assemble import FEATURE_OPTIONS, atomic_json, new_sample, observation_comparison, sha
from ranking import restored_truth, schedule
from rlc_features import QUANTITIES

TIMING = re.compile(
    r'^\[timing\] \S+: sim_s=([\d.]+) setup_collect_s=([\d.]+) '
    r'classify_s=([\d.]+) mat_write_s=([\d.]+)', re.M)
SIGNALS = (*QUANTITIES, 'Icmd1', 'Icmd2', 'limit1', 'limit2')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def select_cases(candidates):
    plan = schedule(candidates, 20, 5)
    triple = next(group for group in plan['test_restoration_groups']
                  if len(group['factors']) == 3)
    ids = {*triple['controls'].values(), triple['base']}
    if any(row['id'] == 'V0097' for row in candidates):
        ids.add('V0097')
    ids.add(next(row['id'] for row in candidates if row['cohort'] == 'train'
                 and len(row['factors']) == 1 and row['id'] != 'N0001'
                 and row['id'] not in ids))
    return [state for state in plan['candidate_ids'] if state in ids], triple['base']


def quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def prepare_worker(run_dir, state_ids, production, source):
    root = run_dir / 'v2'
    root.mkdir(parents=True)
    shutil.copytree(production / 'code', root / 'code')
    (root / 'results').mkdir()
    shutil.copyfile(production / 'results' / 'identity.json', root / 'results' / 'identity.json')
    for folder in ('temp', 'cache', 'codegen', 'matlab_prefs_R2023b'):
        (root / 'runtime' / folder).mkdir(parents=True)
    (root / 'benchmark.marker').touch()
    worklist = run_dir / 'worklist.json'
    atomic_json(worklist, state_ids)
    entry = source / 'campaign_v2'
    runner = entry / 'hwc_run.m'
    simulator_dir = root / 'code' / 'development' / 'case2' / 'rlc'
    simulator = simulator_dir / 'case2_rlc_simulate.m'
    command = (
        f"addpath({quote(entry)},'-begin');"
        f"addpath({quote(simulator_dir)},'-begin');"
        f"assert(strcmpi(which('hwc_run'),{quote(runner)}),'Benchmark entry point shadowed');"
        f"assert(strcmpi(which('case2_rlc_simulate'),{quote(simulator)}),"
        f"'Frozen V2 simulator was shadowed');"
        f"Simulink.fileGenControl('set','CacheFolder',{quote(root / 'runtime' / 'cache')},"
        f"'CodeGenFolder',{quote(root / 'runtime' / 'codegen')},'createDir',true);"
        f"hwc_run({quote(root)},Inf,'','',{quote(worklist)});"
    )
    temporary = str(root / 'runtime' / 'temp')
    env = dict(os.environ, TEMP=temporary, TMP=temporary, TMPDIR=temporary,
               MATLAB_PREFDIR=str(root / 'runtime' / 'matlab_prefs_R2023b'),
               HWC_PYTHON_EXE=sys.executable)
    return root, command, env


def run_stage(stage, workers, ids, production, source, matlab):
    allocations = [ids[i::workers] for i in range(workers)]
    configs = [prepare_worker(stage / f'worker{i + 1}', allocation, production, source)
               for i, allocation in enumerate(allocations)]
    processes = []
    began = time.perf_counter()
    try:
        for root, command, env in configs:
            log = root.parent / 'matlab.log'
            print(f'{stage.name} {root.parent.name}: {log}', flush=True)
            with log.open('wb') as stdout, log.with_suffix('.stderr.log').open('wb') as stderr:
                process = subprocess.Popen([str(matlab), '-wait', '-batch', command],
                                           cwd=root, env=env, stdout=stdout, stderr=stderr)
            processes.append((process, log))
        while any(process.poll() is None for process, _ in processes):
            for process, log in processes:
                if process.poll() not in (None, 0):
                    raise RuntimeError(f'MATLAB exited {process.returncode}: {log}')
            time.sleep(1)
        for process, log in processes:
            if process.returncode != 0:
                raise RuntimeError(f'MATLAB exited {process.returncode}: {log}')
    finally:
        for process, _ in processes:
            if process.poll() is None:
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               check=False)
    elapsed = time.perf_counter() - began
    roots = [root for root, _, _ in configs]
    timings = [tuple(map(float, match)) for _, log in processes
               for match in TIMING.findall(log.read_text(encoding='utf-8', errors='replace'))]
    fields = ('sim_including_initialization_s', 'setup_and_collect_s',
              'classification_s', 'mat_write_s')
    return roots, dict(wall_seconds=elapsed, timed_jobs=len(timings),
                       worker_seconds=dict(zip(fields, map(sum, zip(*timings)))))


def index_results(roots, ids):
    indexed = {}
    for root in roots:
        for path in (root / 'results' / 'outcomes').glob('*.json'):
            row = read_json(path)
            state_id = row['state_id']
            if state_id in indexed or path.stem != state_id or row['status'] not in ('confirmed', 'rejected'):
                raise ValueError(f'Duplicate or invalid terminal outcome: {path}')
            indexed[state_id] = (row, root)
    if set(indexed) != set(ids):
        raise ValueError(f'Worker outcomes differ from requested cases: {set(indexed) ^ set(ids)}')
    return indexed


def compare_records(state, root_a, root_b):
    mats = [{p.name: p for p in (root / 'results' / 'raw').glob(state + '__*.mat')}
            for root in (root_a, root_b)]
    if not mats[0] or mats[0].keys() != mats[1].keys():
        raise ValueError(f'{state}: simulation points or attempts differ')
    peak_normalized = 0.0
    for name in sorted(mats[0]):
        a, b = (loadmat(paths[name], simplify_cells=True)['record'] for paths in mats)
        for field in ('state_id', 'kind', 'Ts', 'multiplier', 'status', 'usable'):
            if a[field] != b[field]:
                raise ValueError(f'{name}: {field} differs')
        for field in ('status', 'steady', 'aviation', 'early'):
            if a.get('label_metrics', {}).get(field) != b.get('label_metrics', {}).get(field):
                raise ValueError(f'{name}: supply classification {field} differs')
        if not a['usable']:
            continue
        for field in ('time', *SIGNALS):
            x, y = np.asarray(a[field]), np.asarray(b[field])
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f'{name}: invalid {field}')
            if field.startswith('limit'):
                if not np.array_equal(x, y):
                    raise ValueError(f'{name}: limiter flag {field} differs')
            else:
                normalized = float(np.max(np.abs(x - y))) / max(1., float(np.max(np.abs(x))))
                peak_normalized = max(peak_normalized, normalized)
                if normalized > (1e-10 if field == 'time' else 1e-6):
                    raise ValueError(f'{name}: {field} waveform differs by {normalized:g}')
    return peak_normalized


def compare(serial, parallel, ids, triple_base, protocol):
    reference, test = (index_results(roots, ids) for roots in (serial, parallel))
    nominal, obs = protocol['nominal'], protocol['observation']
    confirmed = []
    peak = 0.
    for state in ids:
        a, root_a = reference[state]
        b, root_b = test[state]
        fields = ('status', 'reason', 'protocol_key', 'cohort', 'parameters',
                  'factors', 'lambda_low', 'lambda_high', 'Y')
        if any(a[field] != b[field] for field in fields):
            raise ValueError(f'{state}: terminal classification or Y interval differs')
        peak = max(peak, compare_records(state, root_a, root_b))
        for key in ('observation_paths', 'endpoint_paths'):
            if [Path(p).name for p in a[key]] != [Path(p).name for p in b[key]]:
                raise ValueError(f'{state}: {key} differs')
        if a['status'] != 'confirmed':
            continue
        confirmed.append(state)
        x, _ = new_sample(a, root_a, nominal, obs, FEATURE_OPTIONS)
        y, _ = new_sample(b, root_b, nominal, obs, FEATURE_OPTIONS)
        for field in ('Xq', 'Xm', 'C', 'Xq_virtual', 'Xm_virtual', 'C_virtual'):
            if not np.allclose(x[field], y[field], rtol=1e-6, atol=1e-8):
                raise ValueError(f'{state}: graph feature {field} differs')
        if not np.array_equal(x['virtual_mask'], y['virtual_mask']):
            raise ValueError(f'{state}: graph virtual mask differs')
        traces = [loadmat(row['observation_paths'][1], simplify_cells=True)['record']
                  for row in (a, b)]
        if not observation_comparison(*traces, nominal, obs):
            raise ValueError(f'{state}: original observation tolerance exceeded')
    tables = [restored_truth([index[state][0] for state in confirmed])
              for index in (reference, test)]
    if tables[0] != tables[1]:
        raise ValueError('Restoration ranking differs')
    triple = next((row for row in tables[0] if row['base'] == triple_base), None)
    strict = bool(triple and triple['status'] == 'strict_first')
    return dict(confirmed=len(confirmed), outcomes=dict(Counter(reference[id][0]['status']
                for id in ids)), max_normalized_waveform_delta=peak,
                triple_group=triple, strict_triple_verified=strict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--matlab', type=Path, required=True)
    args = parser.parse_args()
    if os.name != 'nt':
        parser.error('Launch this benchmark on the Windows MATLAB server.')
    source = Path(__file__).resolve().parents[1]
    base = args.base.resolve()
    production = base / 'v2'
    matlab = args.matlab.resolve(strict=True)
    for required in ('identity.json', 'pilot_verified.json', 'pilot_graph_verified.json'):
        if not (production / 'results' / required).is_file():
            parser.error(f'Production Pilot has not completed: missing {required}')
    if sha(production / 'code' / 'assemble_v2' / 'rlc_features.py') != sha(
            source / 'assemble_v2' / 'rlc_features.py'):
        parser.error('Benchmark and production graph feature formulas differ.')
    candidates = read_json(production / 'code' / 'data' / 'candidates.json')['candidates']
    protocol = read_json(production / 'code' / 'data' / 'protocol.json')
    states, triple = select_cases(candidates)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run = base / 'benchmarks' / f'parallel_{stamp}_{uuid4().hex[:6]}'
    run.mkdir(parents=True)
    report = dict(cases=states, triple_base=triple, status='RUNNING')
    status_file = run / 'benchmark.json'
    atomic_json(status_file, report)
    print(f'Benchmark report: {status_file}', flush=True)
    try:
        serial, report['serial'] = run_stage(run / 'serial', 1, states, production, source, matlab)
        atomic_json(status_file, report)
        parallel, report['parallel'] = run_stage(run / 'parallel', 2, states, production, source, matlab)
        atomic_json(status_file, report)
        report['quality'] = compare(serial, parallel, states, triple, protocol)
        confirmed = report['quality']['confirmed']
        for stage in ('serial', 'parallel'):
            report[stage]['confirmed_y_per_hour'] = 3600 * confirmed / report[stage]['wall_seconds']
        report['speedup'] = report['serial']['wall_seconds'] / report['parallel']['wall_seconds']
        report['status'] = ('COMPARABLE_STRICT_TRIPLE' if report['quality']['strict_triple_verified']
                            else 'EQUIVALENT_BUT_STRICT_TRIPLE_UNVERIFIED')
    except (Exception, KeyboardInterrupt) as error:
        report.update(status='BLOCKED', error=str(error) or type(error).__name__)
        atomic_json(status_file, report)
        raise
    atomic_json(status_file, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
