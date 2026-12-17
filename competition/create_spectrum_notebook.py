"""Generate the three-task Kaggle notebook with a new FeMoCo refit."""

from create_margin_notebook import build


SOURCES = [
    "goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390",
    "avazaku/gauge-prox-sign-copy-qrom",
    "shreyanshsingh7777/qcc-chemistry-margin-refit-dec16",
]

INTRO = """# Projected spectrum descent for FeMoCo

Syed Asad Ali built the original circuits. This uses the [V25 portfolio](https://www.kaggle.com/code/goodpjw2008/qcc-past-the-one-norm-kink-lb-33-6390), Sargis Khachatryan's [Gauge-Prox coefficients](https://www.kaggle.com/code/avazaku/gauge-prox-sign-copy-qrom), and the [December 16 run](https://www.kaggle.com/code/shreyanshsingh7777/qcc-chemistry-margin-refit-dec16) for the Apache license and inherited V24 notice. Attach these three outputs and the official competition files.

We search the nonnegative coefficient magnitudes by projected nonlinear conjugate gradients. Each step restores the energy gap, both reconstruction errors and the separation from the nearest competing orbital pair. A Gram matrix on symmetric orbital pairs allows us to evaluate changes relative to the checkpoint without subtracting nearly equal large norms.

The build verifies both source archives and all unchanged circuit hashes. It uses the published inverse and DQI results, then runs the official chemistry verifier twice and requires lower cost than the starting checkpoint. The floating-point search path can vary by platform.
"""

INPUT = """gauge = pinned('submission.zip', '59a2e32f09afd313e90910682a1de1fa4811bb7de054626f998ae6c47d087439')
"""

CHECK = """params = stage / 'gauge.npz'
with zipfile.ZipFile(gauge) as z:
    for name in angles:
        if hashlib.sha256(z.read(name)).hexdigest() != members[name]:
            raise ValueError(f'Incompatible angle loader {name}')
    params.write_bytes(z.read(npz))
if sha(params) != '62dfdf86ce1d9095f8dd841e625f2f5f4cb7510fce93cca8d6439ef004207188':
    raise ValueError('Unexpected Gauge-Prox coefficients')

"""


def verify_fit(ceiling):
    return """optimize(params, stage / npz, steps=500)
reports = {}
with threadpool_limits(limits=2):
    for salt in ['', 'recheck']:
        report = verify.verify(chem, salt=salt)
        if report.get('status') != 'PASS' or report['verified_shots'] != 78016:
            raise ValueError(report)
        stats = report['metrics']
        margins = [verify.ERROR_1_THRESHOLD - stats['error_1'],
                   verify.ERROR_2_THRESHOLD - stats['error_2'],
                   stats['E_gap'] - verify.E_GAP_FLOOR]
        if not (report['score'] < COST_CEILING and all(x > 1e-10 for x in margins)):
            raise ValueError(report)
        reports[salt or 'default'] = report
        print('Chemistry passed', salt or 'default', report['score'], 'margins', margins)
""".replace('COST_CEILING', str(ceiling))

NOTICE = """extra = ('\\nDecember 17 uses the Gauge-Prox free-coordinate checkpoint by '
         'Sargis Khachatryan. Modified W and H2_I with projected spectrum descent.\\n')
"""


if __name__ == "__main__":
    build("spectrum_descent", "qcc-spectrum-descent-dec17", "QCC Spectrum Descent Dec17",
          SOURCES, INTRO, INPUT, CHECK + verify_fit(244110342.6710981), NOTICE,
          notice_digest="e6d247ee5adbe7f44f72a6f015780967ef96f8dcf8e753e7861ae3f77a026802")
