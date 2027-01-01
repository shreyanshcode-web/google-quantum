import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import accuracy_path
import build_accuracy
from rotation_screen import best_slack, columns


class LinearModel:
    """One constraint, one free parameter, and a bounded step in the assignment."""
    def evaluate(self, x, derivatives=True):
        values = np.array([0., x[0]])
        if not derivatives:
            return values
        return values, np.array([[0.], [1.]])


class AccuracyPathTests(unittest.TestCase):
    def test_subdivision_reaches_target(self):
        visits = []

        def trial(model, x, desired, jac, scales):
            visits.append((x[0], desired[0]))
            if desired[0] - x[0] > .26:
                raise ValueError("Orbital assignment changed")
            return desired.copy(), np.r_[0., desired]

        initial = np.array([1.])
        with patch.object(accuracy_path, "restore", trial):
            actual = accuracy_path.advance(LinearModel(), initial, np.array([2.]))
        self.assertEqual(visits[:3], [(1., 2.), (1., 1.5), (1., 1.25)])
        np.testing.assert_array_equal(initial, [1.])
        np.testing.assert_array_equal(actual, [2.])

    def test_assignment_failure_cannot_be_ignored(self):
        with patch.object(accuracy_path, "restore", side_effect=ValueError("assignment")):
            with self.assertRaisesRegex(ValueError, "stalled"):
                accuracy_path.advance(LinearModel(), np.ones(1), np.array([2.]))

    def test_bad_limits_are_rejected_before_loading_data(self):
        for margins in ((), (0.,), (.019, .018), (.020,), (-.0001,), (np.nan,)):
            with self.subTest(margins=margins), self.assertRaises(ValueError):
                accuracy_path.fit_path(None, None, margins=margins)

    def test_changed_or_missing_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'submission.zip'
            data = {str(i): bytes([i]) for i in range(18)}
            expected = {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}
            with ZipFile(f, 'w') as z:
                for k, v in data.items():
                    z.writestr(k, v)
            build_accuracy.verify_members(f, expected)
            with self.assertRaisesRegex(ValueError, "contents"):
                build_accuracy.verify_members(f, dict(expected, **{'5': 'incorrect'}))
            with self.assertRaisesRegex(ValueError, "length"):
                build_accuracy.verify_members(f, {})

    def test_cost_and_accuracy_are_checked_separately(self):
        sample = dict(status="PASS", verified_shots=78016, score=242896042.5,
                      metrics=dict(error_1=.019996, error_2=.019996, E_gap=3.9148982))
        with patch.object(build_accuracy.verify, "verify", return_value=sample):
            self.assertEqual(len(build_accuracy.evaluate_fit('folder', 'fit')), 2)
            sample['score'] = 242896101
            with self.assertRaisesRegex(ValueError, "cost"):
                build_accuracy.evaluate_fit('folder', 'fit')
            sample['score'] = 242895130
            sample['metrics']['error_1'] = .019999
            with self.assertRaisesRegex(ValueError, "accuracy"):
                build_accuracy.evaluate_fit('folder', 'fit')

    def test_unknown_or_mismatched_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            audit = base / 'phase_audit.json'
            audit.write_bytes(b'{"sha256": "bad"}')
            with self.assertRaisesRegex(ValueError, 'Unrecognized'):
                build_accuracy.check_source(base)
            (base / 'submission.zip').write_bytes(b'other release')
            profile = dict(audit=build_accuracy.sha(audit), parent="bad")
            with patch.dict(build_accuracy.RELEASES, {"test": profile}):
                self.assertEqual(build_accuracy.release_version(base), 'test')
                with self.assertRaisesRegex(ValueError, 'Archive differs'):
                    build_accuracy.check_source(base)

    def test_publish_creates_new_file_and_preserves_previous_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            archive = base / 'input.zip'
            archive.write_bytes(b'first')
            record = dict(archive=build_accuracy.sha(archive))
            build_accuracy.publish_archive(archive, base, record)
            archive.write_bytes(b'changed')
            with self.assertRaises(FileExistsError):
                build_accuracy.publish_archive(archive, base, record)
            self.assertEqual((base / 'submission.zip').read_bytes(), b'first')
            self.assertEqual(json.loads((base / 'verification.json').read_text()), record)

    def test_local_angle_fit(self):
        x = np.array([[1.], [1.]])
        self.assertAlmostEqual(best_slack(x, np.array([1., -1.]), np.array([.9, .9])), -.1)
        self.assertAlmostEqual(best_slack(x, np.array([1., 1.]), np.array([.9, .9])), .9)

    def test_input_columns(self):
        q = columns(2017)
        for x in (0, 1, 249, 1000, 2016):
            self.assertEqual(sum(((v >> x) & 1) << i for i, v in enumerate(q)), x)

    def test_notebook_matches_builder(self):
        root = Path(__file__).parent
        nb = json.loads((root/'accuracy_path_submission.ipynb').read_text(encoding="utf-8"))
        for i, cell in enumerate(nb['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'cell-{i}', 'exec')
        for name, index in [('accuracy_path.py', 5), ('build_accuracy.py', 6)]:
            src = (root/name).read_text(encoding='utf8').split('if __name__ ==')[0]
            body = '\n'.join(line for line in src.splitlines() if not line.startswith(
                ('from adaptive_refit import', 'from cycle_refit import', 'from accuracy_path import')))
            self.assertEqual(body.strip(), ''.join(nb['cells'][index]['source']).strip())


if __name__ == '__main__':
    unittest.main()
