"""Build the offline three-task notebook from the audited Gauge-Prox V32 output."""

from create_margin_notebook import PREAMBLE, write_notebook
from create_spectrum_notebook import verify_fit


SOURCES = ["areebbb/qai-beyond-the-quantum-frontier-33-64305"]
INTRO = """# Regional DQI decoder and projected chemistry fit

Syed Asad Ali built the original circuits. Attach the competition and [Areeb Ali's audit](https://www.kaggle.com/code/areebbb/qai-beyond-the-quantum-frontier-33-64305) of [Sargis Khachatryan's Gauge-Prox V32](https://www.kaggle.com/sv/384111096). The two new components relative to our earlier run are [Atakan Aldemir's inverse phase correction](https://www.kaggle.com/sv/384068869) and [ViberTeam's regional decoder](https://www.kaggle.com/sv/384085585). Their notices and license accompany the output.

Check the archive and all 18 member hashes. The published decoder check passed with **one value error and zero phase errors** in 102,400 shots. The repetition penalty depends on the judge's sample. The notebook runs a fresh inverse sweep on every input, refits the chemistry coefficients by projected conjugate gradients, and requires two official chemistry passes at lower cost. Only the weight file changes relative to V32.
"""

SETUP = PREAMBLE + """parent = pinned('submission.zip', 'bb9068efae42e292c5b26c44c5cbf6701387d617c8460c8053708a14e05ef32c')
audit = pinned('verification.json', 'd25476d3dd572ddc379ef79ed3fe8963c86fd9886b78c0b85c5275a6da7d5539')
license_path = pinned('LICENSE', 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30')
notice_path = pinned('NOTICE', '1a0aa98e3c4d8e40684850bc6eaf7706bc515caea0f038c11b932fc0e70bc4d8')
source = json.loads(audit.read_text(encoding='utf-8'))
members = source['member_sha256'].copy()
npz = 'dfthcsos/submission.npz'
angles = {f'dfthcsos/angle_k_{k}.kmb' for k in range(15)}
expected_names = angles | {npz, 'dqi.kmb', 'invsqrt.kmb'}
if set(members) != expected_names or sha(parent) != source['submission_sha256']:
    raise ValueError('Unexpected V32 archive or audit')
dqi = source['published_dqi_pass']
if (dqi['status'] != 'PASS' or dqi['verified_shots'] != 102400
        or dqi['circuit_sha256'] != members['dqi.kmb']):
    raise ValueError('Decoder differs from verified source')
print('Published DQI errors', dqi['value_errors'], dqi['phase_errors'])

temp = tempfile.TemporaryDirectory()
stage = Path(temp.name)
chem = stage / 'dfthcsos'
chem.mkdir()
params = stage / 'initial.npz'
with zipfile.ZipFile(parent) as z:
    if len(z.infolist()) != 18 or set(z.namelist()) != expected_names:
        raise ValueError('Unexpected archive entries')
    for name, expected in members.items():
        with z.open(name) as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected contents for {name}')
        if name != 'dqi.kmb':
            (params if name == npz else stage / name).write_bytes(z.read(name))
print('Verified all 18 source hashes')
"""

CHECK = """import kickmix as km
from invsqrt import verify_submission_invsqrt as inv

spec = inv.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=16)
inverse = inv.verify(km.Circuit.from_file(str(stage / 'invsqrt.kmb')), spec,
                     batch_size=64, max_workers=2)
if (inverse['status'] != 'PASS' or inverse['verified_shots'] != 50135232
        or inverse['circuit_sha256'] != members['invsqrt.kmb']
        or inverse['score'] >= 60094.03164783273):
    raise ValueError(inverse)
print('Inverse passed', inverse['verified_shots'], inverse['score'])
""" + verify_fit(244110315.2353682)

EVIDENCE = """          'invsqrt': inverse, 'published_verification': {'dqi': dqi},
          'source_archive': source['submission_sha256']}
"""

NOTICE = """extra = '\\nDecember 17. Refit W and H2_I using projected spectrum descent on V32.\\n'
"""


if __name__ == "__main__":
    write_notebook("regional", "qcc-regional-spectrum-dec17", "QCC Regional Spectrum Dec17",
                   SOURCES, INTRO, SETUP, "spectrum_descent", CHECK, EVIDENCE, NOTICE)
