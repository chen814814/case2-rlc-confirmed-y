import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'assemble_v2'))
from qualify import qualify


class QualificationTests(unittest.TestCase):
    def test_independent_input_acceptance_and_invalid_mat_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / 'v2'
            raw = root / 'results' / 'raw'
            specdir = root / 'results' / 'qualification'
            codedir = root / 'code' / 'data'
            for folder in (raw, specdir, codedir):
                folder.mkdir(parents=True)
            nominal = dict(Vnom=28., Rf1=.05, Lf1=.0005, Cf1=.001,
                           Rf2=.1, Lf2=.001, Cf2=.001, Tau1=.01, Tau2=.02,
                           P1=800., P2=600., Imax1=50., Imax2=50., Rp=100000.)
            obs = dict(Ts=[.001, .0005], baseline_window=[.3, .38],
                       response_windows=[[.4, .6], [.65, .85]],
                       timestep_nominal_rms_tolerance=.01,
                       timestep_dynamic_rms_tolerance=.05,
                       dynamic_scale_floor_fraction=.001)
            (codedir / 'protocol.json').write_text(json.dumps(dict(nominal=nominal,
                                                                    observation=obs)))
            paths = []
            for step, dt in enumerate(obs['Ts'], 1):
                t = np.arange(round(1 / dt) + 1) * dt
                pulse = np.where((t > .4) & (t < .42), .015, 0.) + np.where(
                    (t > .65) & (t < .67), .015, 0.)
                record = dict(state_id='T1', kind='observation', usable=1,
                              Ts=dt, step_index=step, parameters=nominal, time=t)
                for k in (1, 2):
                    n = str(k)
                    record['Vbus' + n] = 28. + .01 * np.sin(2 * np.pi * 10 * t)
                    record['V' + n] = record['Vbus' + n] - .1 - .03 * pulse
                    record['Ifeed' + n] = (20 if k == 1 else 15) + .1 * np.sin(2 * np.pi * 12 * t)
                    record['I' + n] = record['Ifeed' + n].copy()
                    record['Icap' + n] = .01 * np.sin(2 * np.pi * 12 * t)
                    record['Pref' + n] = (800 if k == 1 else 600) * (1 + pulse)
                record['Itru'] = 35 + .1 * np.sin(2 * np.pi * 12 * t)
                path = raw / f'T1_step{step}.mat'
                savemat(path, {'record': record})
                paths.append(str(path))
            specpath = specdir / 'T1.json'
            specpath.write_text(json.dumps(dict(state_id='T1', parameters=nominal,
                                                observation_paths=paths)))
            self.assertTrue(qualify(base, specpath)['passed'])
            self.assertTrue((root / 'results' / 'qualification_results' / 'T1.json').is_file())
            savemat(paths[1], {'record': dict(state_id='T1', kind='observation',
                                              usable=0, Ts=.0005, step_index=2)})
            result = qualify(base, specpath)
            self.assertFalse(result['passed'])
            self.assertIn('identity', result['reason'])


if __name__ == '__main__':
    unittest.main()
