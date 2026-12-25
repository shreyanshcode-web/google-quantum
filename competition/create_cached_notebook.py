"""Offline builder for the adaptive chemistry fit and cached V23 decoder."""
from create_adaptive_notebook import (
    CHECK, DATASETS, INTRO, NOTICE, PACKAGE, SETUP, SOURCES, model_source,
)
from create_margin_notebook import HERE, write_notebook

CACHE_SOURCE = 'lightningv08/33-94229-15-loaders-6-fewer-toffolis'
OVERVIEW = INTRO.split("Run offline")[0].replace(
    "# Adaptive orbital constraints and inverse phase simplification",
    "# Sharing decoder products with six temporary wires",
).replace(
    "The decoder uses the Maoxin123 hybrid and a six-wire cache.",
    "The source decoder is replaced in this experiment."
) + """[Vladislav Lavrentev's V23](https://www.kaggle.com/code/lightningv08/33-94229-15-loaders-6-fewer-toffolis?scriptVersionId=387115919) saved 266 products in the Maoxin123 hybrid. This notebook adds a second optimization using [Atakan Aldemir's column cache](https://www.kaggle.com/code/atakanaldemir/qcc-phase-checks-and-shorter-xor-networks?scriptVersionId=387507305) on V23's wire layout. The inputs to twelve products repeat in a conditional multiply. The output changes span six binary directions. We track them on reset wires, apply them before the second multiply and correct the measurement signs on its original controls. The temporary wires come from a 24-control phase check. Rebuilding that check with less workspace has a cost, so we measure the net change.

Run offline with both pinned notebook outputs, the competition and the public picks dataset attached. The local rewrite test includes an intentionally broken phase correction. The official verifier checks each full decoder run on 102,400 shots. The inverse is checked on every input, and chemistry on two salts. Failures in a different sample can change the score. This uses precompiled components for leaderboard scoring. See the [host clarification](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) on the separate prize requirements.
"""

INPUTS = SETUP[:SETUP.index('decoder = {}')] + SETUP[SETUP.index('temp = tempfile.'):].replace(
    'and two published DQI reports', 'from V3'
) + """
v23 = pinned('submission.zip', '2cf2b9fe822c5e30b2ad3a89d76913e5604217b99e68a09ff9bab2e5caaee0ae')
v23_metadata = pinned('circuit_sources.json', '9b6028ca61b1501cdd51b39603b44fbecd7f2f64b080cd0dff38e4461d3e956e')
v23_notice = pinned('NOTICE', 'ad20cc74d8529b952ee4dd0b1f9955bbe602d6f830047a6acb3165b1082ebae7')
meta = json.loads(v23_metadata.read_text(encoding='utf8'))
if meta['archive_sha256'] != sha(v23):
    raise ValueError('Mismatched V23 archive')
with zipfile.ZipFile(v23) as z:
    if len(z.infolist()) != 18 or set(z.namelist()) != expected_names:
        raise ValueError('Unexpected V23 files')
    with z.open('dqi.kmb') as src, (stage / 'original.kmb').open('wb') as dst:
        shutil.copyfileobj(src, dst, length=4*1024*1024)
"""
VERIFY = """
import subprocess
circuit = stage / 'dqi.kmb'
cache_report = build_decoder(stage / 'original.kmb', circuit)
members['dqi.kmb'] = sha(circuit)
if members['dqi.kmb'] != 'a099714073a89152b41269a58d2e301fee3f55db546efde9f2d5ed9495a69eee':
    raise ValueError('Unexpected compiled decoder bytes')
print('Window check', cache_report, flush=True)
decoder = {}
verifier = official / 'verifiers/dqi/verify_submission_dqi.py'
child_env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(official / 'kickmix'),
                 str(official / 'verifiers'), os.environ.get('PYTHONPATH', '')]))
for salt in ['', 'recheck']:
    proc = subprocess.run([sys.executable, str(verifier), str(circuit),
                           '--num-shots', '102400', '--max-workers', '4', '--salt', salt],
                          env=child_env, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-800:] + proc.stderr[-800:])
    info = json.loads(proc.stdout)
    if (info['status'] != 'PASS' or info['circuit_sha256'] != members['dqi.kmb']
            or info['verified_shots'] != 102400 or info['num_qubits'] != 900
            or info['toffoli_count'] >= 315410):
        raise ValueError(info)
    decoder[salt or 'default'] = info
    (out / ('dqi-' + (salt or 'default') + '.json')).write_text(json.dumps(info, indent=2))
    print('DQI', salt or 'default', info['score'], info['toffoli_count'],
          info['value_errors'], info['phase_errors'], flush=True)
"""
RECORD = """          'invsqrt': inverse, 'dqi': decoder, 'window': cache_report,
          'source_archive': sha(parent), 'decoder_archive': sha(v23),
          'input_weights': sha(params), 'assignment': fit, 'phase_blocks': blocks,
          'dataset': 'manwithacat/vqcc-apache-public-picks'}
"""
CREDITS = NOTICE.replace(
    'Atakan Aldemir V3 decoder and 15 loaders remain unchanged.',
    '15 V3 loaders remain unchanged. Added a six-wire product cache from Atakan Aldemir V3 '
    'to Vladislav Lavrentev V23 and rebuilt the measured phase check.'
) + """
extra += '\\n' + v23_notice.read_text(encoding='utf8')
credit_dir = out / 'decoder_credits'
credit_dir.mkdir(exist_ok=True)
for item in v23_notice.parent.iterdir():
    if item.is_file() and (item.name.endswith(('LICENSE', 'NOTICE')) or item.name == 'CITATION.cff'):
        shutil.copyfile(item, credit_dir / item.name)
"""


def cached_model():
    return model_source() + '\n\n' + (HERE / 'decoder_cache.py').read_text(encoding='utf8')


if __name__ == '__main__':
    import sys
    compact = '--compact' in sys.argv
    check = CHECK
    overview = OVERVIEW
    if compact:
        check = check.replace('members[path.name] = encode(simplified, path)',
                              'simplified = cancel_commuting_pairs(simplified)\n'
                              'members[path.name] = encode(simplified, path)\n'
                              "if members[path.name] != 'd9371d93a3e815c767f0cabd478c78effc5227af3676c7b2f66aa036f99db7b3':\n"
                              "    raise ValueError('Unexpected compact inverse')")
        overview += '\nThe compact variant cancels commuting gate pairs. It removes 3,948 uncharged operations and preserves the phase function.\n'
    write_notebook('compact' if compact else 'cached',
                   'qcc-compact-dec25' if compact else 'qcc-six-wire-decoder-dec25',
                   'QCC Compact Dec25' if compact else 'QCC Six Wire Decoder Dec25',
                   [*SOURCES, CACHE_SOURCE], overview, INPUTS, 'adaptive_refit',
                   check + VERIFY, RECORD, CREDITS, datasets=DATASETS,
                   model_source=cached_model(), package_start=PACKAGE)
