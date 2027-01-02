import copy
import inspect
import json
from pathlib import Path
import unittest

from build_loader_refit import NPZ
import integrate_release as release


def reports():
    members = {f'dfthcsos/angle_k_{k}.kmb': f'loader-{k}' for k in range(15)}
    members.update({NPZ: 'fit', 'invsqrt.kmb': 'same', 'dqi.kmb': 'old'})
    panel = dict(status='PASS', verified_shots=78016, toffoli_count=12760,
                 num_qubits=405, score=242174832.19,
                 metrics=dict(gap_in_domain=True, error_1=.019996, error_2=.019996))
    component = dict(status='PASS', verified_shots=102400, value_errors=0, phase_errors=0,
                     circuit_sha256='new', score=304226179648)
    previous = dict(members=members, chemistry={'default': panel, 'second-panel': panel},
                    published={'inverse': {}, 'dqi': {'score': 304234774173}})
    public = dict(eligible=True, members={**members, NPZ: 'other', 'dqi.kmb': 'new'},
                  tasks={'inverse': {}, 'dqi': component})
    return previous, public


class ComparisonTests(unittest.TestCase):
    def test_one_changed_member(self):
        previous, public = reports()
        combined = release.compare_release(previous, public)
        self.assertEqual(combined, {**previous['members'], 'dqi.kmb': 'new'})
        self.assertEqual(public['members'][NPZ], 'other')

    def test_bad_release(self):
        previous, public = reports()
        for key, value in [('score', 304234774173), ('score', float('nan')),
                           ('verified_shots', 1), ('value_errors', 1), ('phase_errors', 1),
                           ('circuit_sha256', 'wrong')]:
            bad = copy.deepcopy(public)
            bad['tasks']['dqi'][key] = value
            with self.assertRaises(ValueError):
                release.compare_release(previous, bad)
        for name, digest in [('dqi.kmb', 'old'), ('invsqrt.kmb', 'other'),
                             ('unexpected', 'file'), ('dfthcsos/angle_k_0.kmb', 'bad')]:
            bad = copy.deepcopy(public)
            bad['members'][name] = digest
            with self.assertRaises(ValueError):
                release.compare_release(previous, bad)
        del previous['chemistry']['second-panel']
        with self.assertRaises(ValueError):
            release.compare_release(previous, public)

    def test_hosted_comparison(self):
        path = Path(__file__).with_name('release_comparison_submission.ipynb')
        notebook = json.loads(path.read_text(encoding='utf8'))
        scope = {'__name__': 'test'}
        for cell in notebook['cells'][1:-1]:
            exec(''.join(cell['source']), scope)
        source = '\n'.join(''.join(c['source']) for c in notebook['cells'])
        for fn in [release.compare_release, release.integrate, release.publish_archive]:
            self.assertIn(inspect.getsource(fn).strip(), source)
        for key in ('PARENTS', 'PUBLIC_AUDIT', 'PUBLIC_MODS'):
            self.assertEqual(scope[key], getattr(release, key))
        self.assertEqual(scope['compare_release'](*reports()), release.compare_release(*reports()))


if __name__ == '__main__':
    unittest.main()
