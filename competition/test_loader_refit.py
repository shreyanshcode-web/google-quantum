import copy
import inspect
import io
import json
from pathlib import Path
import unittest

import numpy as np
import build_loader_refit as build
from loader_signs import check_table


def fit(**overrides):
    arrays = dict(angle_words=np.arange(2), W=np.ones(3), H2_I=np.zeros(3))
    stream = io.BytesIO()
    np.savez(stream, **{**arrays, **overrides})
    stream.seek(0)
    return stream


class LoaderTest(unittest.TestCase):
    def test_product_and_sign(self):
        lines = ['CCX q0 q1 q3', 'CX q3 q2', 'HMR q3 b0', 'CZ q0 q1 if b0']
        self.assertEqual(check_table(lines, [10, 12, 0], [10, 12, 8], 4, 4), (1, 1))
        with self.assertRaisesRegex(ValueError, 'Bad phase'):
            check_table(lines[:-1], [10, 12, 0], [10, 12, 8], 4, 4)
        with self.assertRaisesRegex(ValueError, 'Uncleared workspace'):
            check_table(lines[:2], [10, 12, 0], [10, 12, 8], 4, 4)
        with self.assertRaisesRegex(ValueError, 'Wrong selection'):
            check_table(lines, [10, 12, 0], [10, 12, 1], 4, 4)

    def test_separate_measurement_outcomes(self):
        with self.assertRaisesRegex(ValueError, 'Bad phase'):
            check_table(['CX q0 q1', 'HMR q1 b0', 'CX q0 q1', 'HMR q1 b1'], [2], [2], 2, 2)
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            check_table(['HMR q1 b0', 'HMR q1 b0'], [2], [2], 2, 2)
        with self.assertRaisesRegex(ValueError, 'Conditional'):
            check_table(['HMR q1 b0', 'X q0 if b0'], [2], [2], 2, 2)
        with self.assertRaisesRegex(ValueError, 'Untracked'):
            check_table(['Z q0 if b0'], [2], [2], 2, 2)
        check_table(['X q1', 'CX q0 q1', 'HMR q1 b0', 'Z q0 if b0',
                     'NEG if b0', 'SWAP q0 q1', 'SWAP q0 q1'], [2], [2], 2, 2)

    def test_only_coefficients_change(self):
        np.testing.assert_array_equal(build.read_words(fit(), fit(W=np.zeros(3))), np.arange(2))
        for change in [dict(angle_words=np.array([0, 2])), dict(H2_I=np.zeros(4)),
                       dict(W=np.full(3, np.nan)), dict(extra=np.ones(1))]:
            with self.assertRaises(ValueError):
                build.read_words(fit(), fit(**change))

    def test_regression_checks(self):
        report = dict(status='PASS', verified_shots=78016, toffoli_count=12760,
                      num_qubits=405, score=242174832.19,
                      metrics=dict(gap_in_domain=True, error_1=.019996, error_2=.019996))
        build.check_panel(report, 12760)
        for key, value in [('status', 'FAIL'), ('verified_shots', 78015), ('score', np.nan),
                           ('num_qubits', 406), ('toffoli_count', 12761),
                           ('error_2', .019999), ('gap_in_domain', False)]:
            bad = copy.deepcopy(report)
            (bad if key in bad else bad['metrics'])[key] = value
            with self.assertRaises(ValueError):
                build.check_panel(bad, 12760)

    def test_notebook_matches_local_code(self):
        root = Path(__file__).resolve().parent
        notebook = json.loads((root/'loader_refit_submission.ipynb').read_text(encoding='utf8'))
        scope = {'__name__': 'replay'}
        for cell in notebook['cells'][2:-1]:
            exec(''.join(cell['source']), scope)
        for fn in (build.read_words, build.rebuild, build.check_loaders, check_table,
                   build.check_panel, build.build_loader_refit, build.snapshot):
            self.assertIn(inspect.getsource(fn).strip(),
                          '\n'.join(''.join(c['source']) for c in notebook['cells']))
        for key in ('V40_REPORT', 'FIT_REPORTS', 'CREDITS', 'VERIFIER'):
            self.assertEqual(scope[key], getattr(build, key))


if __name__ == '__main__':
    unittest.main()
