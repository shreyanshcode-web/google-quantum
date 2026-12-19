"""Build the offline notebook for the December 19 portfolio."""
from create_margin_notebook import HERE, PREAMBLE, write_notebook
from create_spectrum_notebook import verify_fit


DATASETS = ["manwithacat/vqcc-apache-public-picks"]
SOURCES = [
    "helloromiro/vqcc-two-adders-earlier-lb-33-64708",
    "areebbb/qai-hidden-costs-of-quantum-circuits-33-64372",
    "kalidenaiarys/vqcc-33-64318-lb-seven-controls-dfthc-refit",
]
INTRO = """# Earlier carry measurement and a four-cycle chemistry refit

[Syed Asad Ali](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) built the original circuits. This portfolio uses [Roman M's early measurement](https://www.kaggle.com/code/helloromiro/vqcc-two-adders-earlier-lb-33-64708) on Atakan Aldemir's inverse and [Youich Wada's decoder](https://www.kaggle.com/code/youichwada/vqcc-33-64372-two-window-dqi-coset-dfthc). We check the decoder against [Areeb Ali's archived verification](https://www.kaggle.com/code/areebbb/qai-hidden-costs-of-quantum-circuits-33-64372). Its published sample recorded one value error and zero phase errors. The judge may draw a different sample.

[James Barlow's public dataset](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks) supplies [Kaliden Aiarys' checkpoint](https://www.kaggle.com/code/kalidenaiarys/vqcc-33-64318-lb-seven-controls-dfthc-refit), based on kozykappa's deep refit. We fit W and H2_I with limited-memory BFGS, protect three pair assignments and a directed three-orbital cycle, and restore the energy gap and both reconstruction errors after each step. The four cycles also appear in Roman M's margin analysis.

Attach the dataset, the three source notebooks and the competition. Run offline. The inverse is checked on every legal input. Both official chemistry checks must beat the dataset checkpoint at the specified margins. The output includes the inherited notices and license. This uses precompiled public circuits for leaderboard scoring. A full circuit generator for the separate prize requirement is outside this notebook.
"""

SETUP = PREAMBLE + """parent = pinned('submission.zip', '70902b0571b8e9aed0b3fdf351df8dc25f46ceddadf96f5bdb21c4144cbcce7a')
notice_path = pinned('NOTICE', '418a6926af01de1ec80eeef4bd2ac8a1dc2480db223ee42dedc4ff693c78bfcc')
license_path = pinned('LICENSE', '4f4f015b67cac4d6786244a5416361cf8cf4e4b24b73fa74acd759b393dd9edd')
data_notice = pinned('NOTICE', '0e4bdc8d9c38d3f4d264b5d9aeab24632eb03b9524cd53346e661dc48752cf59')
fit_notice = pinned('NOTICE.md', '3b9480e68ffe70189cf03e782cbce38fdc4b1e3845066a536e838a1d1c96be59')
audit = pinned('verification.json', 'adbe3135b19766f49de055561ee535df375701f3bf4ff6977335094a18266b27')
source = json.loads(audit.read_text(encoding='utf-8'))
npz = 'dfthcsos/submission.npz'
angles = {f'dfthcsos/angle_k_{k}.kmb' for k in range(15)}
expected_names = angles | {npz, 'dqi.kmb', 'invsqrt.kmb'}
members = source['member_hashes'].copy()
members['invsqrt.kmb'] = '6b4fea0dd9f213401097b9ac8caee5293ed24acb5604a502c2dee14a98b92d42'
members[npz] = '0d58cb083ec2e127086342f6b1c52ba21736542b6c7341684944ada9e307afaa'
dqi = source['source_receipts']['results']['dqi']
if (set(members) != expected_names or dqi['status'] != 'PASS'
        or dqi['verified_shots'] != 102400 or dqi['circuit_sha256'] != members['dqi.kmb']):
    raise ValueError('Wrong portfolio or published decoder check')
print('Published DQI errors', dqi['value_errors'], dqi['phase_errors'])
params = data_notice.parent / 'circuits/chemistry/42370b3f9943/submission.npz'
if sha(params) != 'ac5f6804244776e8daa7adcd90c5c03d02a4a128fc522fd2e6711167a0ffc378':
    raise ValueError('Changed dataset checkpoint')
temp = tempfile.TemporaryDirectory()
stage = Path(temp.name)
chem = stage / 'dfthcsos'
chem.mkdir()
with zipfile.ZipFile(parent) as z:
    if len(z.infolist()) != 18 or set(z.namelist()) != expected_names:
        raise ValueError('Unexpected archive entries')
    for name, expected in members.items():
        with z.open(name) as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected parent bytes for {name}')
        if name in angles:
            path = params.parent / Path(name).name
            if sha(path) != expected:
                raise ValueError(f'Incompatible angle loader {name}')
            shutil.copyfile(path, stage / name)
        elif name == 'invsqrt.kmb':
            (stage / name).write_bytes(z.read(name))
print('Checked all 18 parent hashes and all 16 chemistry files')
"""

CHECK = """import kickmix as km
from invsqrt import verify_submission_invsqrt as inv

spec = inv.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
inverse = inv.verify(km.Circuit.from_file(str(stage / 'invsqrt.kmb')), spec,
                     batch_size=2044, max_workers=1)
if (inverse['status'] != 'PASS' or inverse['verified_shots'] != 3133452
        or inverse['circuit_sha256'] != members['invsqrt.kmb'] or inverse['score'] >= 60076):
    raise ValueError(inverse)
print('Inverse passed', inverse['verified_shots'], inverse['score'])
""" + verify_fit(244110052.7112674).replace(
    "optimize(params, stage / npz, steps=500)", "fit_cycles(params, stage / npz)")

EVIDENCE = """          'invsqrt': inverse, 'published_verification': {'dqi': dqi},
          'source_archive': sha(parent), 'input_weights': sha(params),
          'cycles': CYCLES, 'dataset': 'manwithacat/vqcc-apache-public-picks'}
"""

NOTICE = """extra = ('\\nDecember 19. Original circuit builder Syed Asad Ali. '
         'Roman M early measurement on Atakan Aldemir inverse, Youich Wada decoder. '
         'Replaced W and H2_I using projected L-BFGS with four cycle margins on '
         'Kaliden Aiarys and kozykappa weights from James Barlow’s public picks.\\n'
         + data_notice.read_text(encoding='utf-8') + '\\n' + fit_notice.read_text(encoding='utf-8'))
"""


def model_source():
    core = (HERE / "spectrum_descent.py").read_text(encoding="utf-8").split("def descend(")[0]
    solver = (HERE / "cycle_refit.py").read_text(encoding="utf-8").split("CYCLES = ", 1)[1]
    return "from pathlib import Path\n" + core[core.index("import numpy as np"):] + "CYCLES = " + solver


if __name__ == "__main__":
    write_notebook("cycle", "qcc-four-cycle-refit-dec19", "QCC Four Cycle Refit Dec19",
                   SOURCES, INTRO, SETUP, "cycle_refit", CHECK, EVIDENCE, NOTICE,
                   datasets=DATASETS, model_source=model_source())
