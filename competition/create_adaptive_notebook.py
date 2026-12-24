"""Build the December 24 private Kaggle notebook for the adaptive portfolio."""
from create_cycle_notebook import DATASETS, model_source as cycle_source
from create_margin_notebook import HERE, PREAMBLE, PACKAGE_START, write_notebook
from create_spectrum_notebook import verify_fit

SOURCES = ["atakanaldemir/qcc-phase-checks-and-shorter-xor-networks"]
INTRO = """# Adaptive orbital constraints and inverse phase simplification

[Syed Asad Ali](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) built the original circuits. This run starts with [Atakan Aldemir's V3](https://www.kaggle.com/code/atakanaldemir/qcc-phase-checks-and-shorter-xor-networks?scriptVersionId=387507305) and [Ertuğrul Özer's chemistry checkpoint](https://www.kaggle.com/code/ozertuu/qcc-j5-portfolio-gm-33-824940) from [James Barlow's public circuit catalogue](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks). The decoder uses the Maoxin123 hybrid and a six-wire cache. The inverse comes from [lijiancheng123's V30](https://www.kaggle.com/code/lijiancheng123/33-93702-lb-1-public-notebook-33-rotations). Loader credits include Moran Zavdi and Vladislav Lavrentev.

For each orbital, solve a second matching with its original match excluded. Protect each distinct near-tie and recheck the minimum separation after the constrained W and H2_I fit. The table must agree on all 91,425 angle words. The operator identity S(a) S(b) S†(a XOR b) = CZ(a,b) simplifies 529 blocks as in [Kaliden Aiarys' phase work](https://www.kaggle.com/code/kalidenaiarys/vqcc-33-94667-phase-blocks-and-dqi-sensitivity). This reduces operation count. The charged gate counts stay the same.

Run offline with the competition, V3 and the public picks dataset attached. The two full decoder reports belong to the unchanged published decoder. Fresh checks cover all inverse inputs once and two chemistry salts. The private judge uses a different draw. This leaderboard entry uses public compiled circuits and does not supply every original generator.
"""

SETUP = PREAMBLE + """parent = pinned('submission.zip', 'bd7dea47f063cf78fd9f4c3b72e19cc4d8f00a63f93c1ccc200c464f2bcea9f4')
receipt = pinned('phase_audit.json', 'd693e00bd9454bfebfcf6e74a677dd42c07fb372eae923b1c1ae08e9922bf918')
params = pinned('3ca10eec8dc9.npz', '87e0795bfbfb6a4dd99947a3ecfb064c380da100f69af1dae5e4c7464fc36b54')
data_notice = pinned('NOTICE', '0e4bdc8d9c38d3f4d264b5d9aeab24632eb03b9524cd53346e661dc48752cf59')
license_path = pinned('LICENSE', 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30')
notice_path = pinned('NOTICE', '4683ceed4734faae878fe129daa680b9e7082e20f44c4d4d02cc18f15379c3c3')
source = json.loads(receipt.read_text(encoding='utf8'))
members = source['members'].copy()
npz = 'dfthcsos/submission.npz'
angles = {f'dfthcsos/angle_k_{k}.kmb' for k in range(15)}
expected_names = angles | {npz, 'dqi.kmb', 'invsqrt.kmb'}
if source['sha256'] != sha(parent) or set(members) != expected_names:
    raise ValueError('Unexpected release metadata')
decoder = {}
for file, digest in [('dqi-full.json', '06ce11ab110ad317cfab8b12edc939d97a6e1702cfb3e4111c063220203be94f'),
                     ('dqi-alternate-full.json', 'c1b03c990e84b3dccd77cefd10fde9f41974de1da5b53508030a92e7b5f812ab')]:
    report = json.loads(pinned(file, digest).read_text())
    if (report['status'] != 'PASS' or report['verified_shots'] != 102400 or
            report['value_errors'] or report['phase_errors'] or
            report['circuit_sha256'] != members['dqi.kmb']):
        raise ValueError(report)
    decoder[file] = report

temp = tempfile.TemporaryDirectory()
stage = Path(temp.name)
chem = stage / 'dfthcsos'
chem.mkdir()
with zipfile.ZipFile(parent) as z:
    if len(z.infolist()) != 18 or set(z.namelist()) != expected_names:
        raise ValueError('Unexpected source members')
    for name, expected in members.items():
        with z.open(name) as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected source bytes for {name}')
        if name != 'dqi.kmb':
            (stage / name).write_bytes(z.read(name))
print('Checked the source archive, 18 members and two published DQI reports')
"""

CHECK = """import kickmix as km
from invsqrt import verify_submission_invsqrt as inv

with np.load(params, allow_pickle=False) as new, np.load(stage / npz, allow_pickle=False) as old:
    if (set(new.files) != set(old.files) or new['angle_words'].shape != (1219, 75) or
            {k for k in new.files if not np.array_equal(new[k], old[k])} != {'W', 'H2_I'}):
        raise ValueError('Incompatible chemistry checkpoint')

path = stage / 'invsqrt.kmb'
raw = str(km.Circuit.from_file(str(path))).splitlines()
def encode(lines, dst):
    km.Circuit('\\n'.join(lines)+'\\n').to_file(str(dst), format='kmb')
    return sha(dst)
if encode(raw, stage / 'roundtrip.kmb') != members[path.name]:
    raise ValueError('KMX export lost rotation precision')
simplified, blocks = compact_pairs(raw)
if blocks != 529 or len(simplified) != len(raw) - blocks*4:
    raise ValueError('Unexpected phase structure')
members[path.name] = encode(simplified, path)
spec = inv.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
inverse = inv.verify(km.Circuit.from_file(str(path)), spec, batch_size=2044, max_workers=1)
if (inverse['status'] != 'PASS' or inverse['verified_shots'] != 3133452 or
        inverse['circuit_sha256'] != members[path.name] or inverse['score'] >= 58599):
    raise ValueError(inverse)
print('Inverse passed', inverse['verified_shots'], inverse['score'])
""" + verify_fit(243995920.2960325).replace(
    "optimize(params, stage / npz, steps=500)", "fit = adaptive_refit(params, stage / npz)")

PACKAGE = PACKAGE_START.replace(
    "(stage / npz).open('rb') if name == npz", "(stage / name).open('rb') if (stage / name).is_file()")
EVIDENCE = """          'invsqrt': inverse, 'published_verification': {'dqi': decoder},
          'source_archive': sha(parent), 'input_weights': sha(params), 'assignment': fit,
          'phase_blocks': blocks, 'dataset': 'manwithacat/vqcc-apache-public-picks'}
"""
NOTICE = """extra = ('\\nDec 24. Adaptive assignment-constrained refit of W and H2_I from the '
         'Ertugrul Ozer J5 checkpoint. Simplified 529 phase blocks following Kaliden Aiarys. '
         'Atakan Aldemir V3 decoder and 15 loaders remain unchanged.\\n'
         + data_notice.read_text(encoding='utf-8'))
for folder in ['inverse_credits', 'chemistry_credits']:
    src = parent.parent / folder
    if src.is_dir():
        shutil.copytree(src, out / folder, dirs_exist_ok=True)
"""


def model_source():
    adaptive = (HERE / 'adaptive_refit.py').read_text(encoding='utf-8')
    compact = (HERE / 'compact_inverse.py').read_text(encoding='utf-8')
    return cycle_source() + '\n\n' + adaptive[adaptive.index('def nearest_assignments'):] + '\n\n' + compact


if __name__ == '__main__':
    write_notebook('adaptive', 'qcc-adaptive-orbitals-dec24', 'QCC Adaptive Orbitals Dec24',
                   SOURCES, INTRO, SETUP, 'adaptive_refit', CHECK, EVIDENCE, NOTICE,
                   datasets=DATASETS, model_source=model_source(), package_start=PACKAGE)
