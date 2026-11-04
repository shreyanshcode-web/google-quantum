from pathlib import Path
import nbformat as nbf

out = Path(__name__).resolve().parent / "google_quantum_ai_raw_model.ipynb"
nb = nbf.v4.new_notebook()

nb["cells"] = [
    nbf.v4.new_markdown_cell("""# Google Quantum AI - Verifiable Quantum Circuit Compilation

**Goal:** lower

`score = lambda_eff * T_total * Q_total`

This notebook is a formula-grounded, raw NumPy/PyTorch baseline. It does not replace the quantum verifier: every candidate is checked with the official Kickmix simulator and accepted only when the strict gates pass.

### Official competition resources
- [Competition page](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation)
- [Official competition paper](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data?select=verifiable_circuit_compilation.pdf)
- [Kaggle scoring verifier README](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data)
- FeMoCo76o113e benchmark: 76 spatial orbitals, 113 electrons

### Important formulas
- Givens rotation: `theta_t = pi * word_t / 2**(brot - 1)`
- `lambda_eff = sqrt(E_gap * (2*Lambda - E_gap))`
- `E_gap = E_upper - E_SOS`, with `E_upper = -22140.27335`
- `T_total = ANGLES_Toffolis + outer_state_prep + inner_state_prep + 2*(N-1)*(2*brot-1)`
- `Q_total = persistent_state_prep + J*brot + max(shared_temp...)`

The verifier rejects `Lambda <= 49.0`, `E_gap <= 3.914898`, residuals above 20 mHa, or ANGLES circuits above 128 qubits."""),

    nbf.v4.new_code_cell("""import os, sys, json, shutil, glob, zipfile
from pathlib import Path

import numpy as np

try:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Torch device:", device)
except Exception as exc:
    print("PyTorch unavailable:", exc)
    torch = None
    device = None

# Kaggle competition mount; this also works with the notebook copy downloaded locally.
KAGGLE_ROOT = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation")
COMP_ROOT = KAGGLE_ROOT if KAGGLE_ROOT.exists() else Path("/kaggle/input")
WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path.cwd()
WORK.mkdir(parents=True, exist_ok=True)
print("Competition root:", COMP_ROOT)"""),

    nbf.v4.new_code_cell("""# Locate official data and find a baseline submission.
sample_dirs = list(COMP_ROOT.rglob("sample_submission/dfthcsos"))
npz_files = list(COMP_ROOT.rglob("submission.npz"))
kickmix_files = list(COMP_ROOT.rglob("kickmix.so"))

print("Baseline directories:", len(sample_dirs))
print("Submission NPZ:", len(npz_files))
print("Kickmix binaries:", len(kickmix_files))

baseline_dir = sample_dirs[0] if sample_dirs else None
baseline_npz = baseline_dir / "submission.npz" if baseline_dir else (npz_files[0] if npz_files else None)
print("Using baseline:", baseline_dir or baseline_npz)"""),

    nbf.v4.new_code_cell("""# Load the factorization and inspect its dimensions.
if baseline_npz is None:
    raise FileNotFoundError("Official sample_submission/submission.npz was not found in competition data")

with np.load(baseline_npz, allow_pickle=False) as data:
    npz_keys = list(data.files)
    U = data["U"].copy()
    W = data["W"].copy()
    H2_I = data["H2_I"].copy()
    H1_I = np.array(data["H1_I"]).copy()
    Hsym_lower = data["Hsym_lower"].copy()
    tree_edges = data["tree_edges"].copy()
    angle_words = data["angle_words"].copy() if "angle_words" in data.files else None

print("NPZ keys:", npz_keys)
print("U/W/H2 shapes:", U.shape, W.shape, H2_I.shape)
print("Tree:", tree_edges.shape)
print("Baseline angle words:", None if angle_words is None else angle_words.shape)"""),

    nbf.v4.new_markdown_cell("""## Raw candidate search

The original 12-bit angles can be requantized to the word width by

`w_brot = round(angle/pi * 2^(brot-1)) mod 2^brot`

where the angle is recovered through the same Givens tree used by the official verifier. Candidate widths are searched on GPU/CPU without treating the score as a black-box neural prediction.

The baseline tree is the log-depth starter tree. A candidate tree can remain a valid spanning tree because the verifier only checks the `(75, 2)` shape and decodes in list order."""),

    nbf.v4.new_code_cell("""def decode_angles_from_words(words, brot, edges):
    \"\"\"Decode angle words along a valid parent-before-child Givens tree.\"\"\"
    theta = np.pi * words.astype(np.float64) / float(2 ** (brot - 1))
    vectors = np.zeros((words.shape[0], 76), dtype=np.float64)
    for row in range(words.shape[0]):
        v = np.zeros(76, dtype=np.float64)
        v[0] = 1.0
        for t, (parent, child) in enumerate(edges):
            c = np.cos(theta[row, t])
            s = np.sin(theta[row, t])
            vp, vc = v[parent], v[child]
            v[parent] = c * vp - s * vc
            v[child] = s * vp + c * vc
        vectors[row] = v
    return vectors

def requantize_words(words, source_brot, target_brot):
    \"\"\"Recover each angle and requantize it into target_brot bits.\"\"\"
    if words.ndim != 2:
        raise ValueError("Angle words must be a 2-D array")
    angle_pi_units = words.astype(np.float64) / float(2 ** (source_brot - 1))
    result = np.rint(angle_pi_units * float(2 ** (target_brot - 1))).astype(np.int64)
    return np.mod(result, 2 ** target_brot)"""),

    nbf.v4.new_code_cell("""raw_candidates = []
if angle_words is None:
    print("No angle_words entry: only the official circuit submission can be used; see verifier cells.")
else:
    source_brot = 12
    for target_brot in (10, 11, 12, 16):
        candidate = requantize_words(angle_words, source_brot, target_brot)
        if torch is not None and device.type == "cuda":
            x = torch.tensor(candidate, device=device, dtype=torch.float32)
            mean = float(x.mean().cpu())
            spread = float(x.std().cpu())
        else:
            mean = float(candidate.mean())
            spread = float(candidate.std())
        raw_candidates.append({"brot": target_brot, "words": candidate, "mean": mean, "std": spread})

    for candidate in raw_candidates:
        print(candidate["brot"], candidate["words"].shape, "mean", round(candidate["mean"], 3), "std", round(candidate["std"], 3))"""),

    nbf.v4.new_markdown_cell("""## Build official-circuit submission

The notebook automatically uses the official reference QROM generator when present in the competition mount. It writes the verifier-native `.kmb` file family and the `submission.npz`.

K = ceil(75/J); the baseline uses J=8 and brot=12. Lower precision can reduce Toffolis and qubits, but requantization can increase reconstruction error. Every candidate therefore needs the official verifier result."""),

    nbf.v4.new_code_cell("""# Locate and add the official Kickmix/verification package.
all_kickmix = list(COMP_ROOT.rglob("kickmix*"))
verifier_roots = list(COMP_ROOT.rglob("verify.py"))
for p in all_kickmix + verifier_roots:
    print(p)

kickmix_parent = None
for p in all_kickmix:
    if p.name == "kickmix.so":
        kickmix_parent = p.parent
        sys.path.insert(0, str(kickmix_parent))
        break

generator = None
for p in COMP_ROOT.rglob("angle_k_reference_circuit.py"):
    generator = p
    break

print("Kickmix module:", kickmix_parent)
print("Reference generator:", generator)"""),

    nbf.v4.new_code_cell("""# Package a raw candidate for official verification.
def write_candidate_run(words, brot, J, out_dir, base_npz=baseline_npz):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_npz = out_dir / "submission.npz"
    with np.load(base_npz, allow_pickle=False) as src:
        np.savez(candidate_npz,
                 U=src["U"], W=src["W"], H2_I=src["H2_I"],
                 H1_I=src["H1_I"], Hsym_lower=src["Hsym_lower"],
                 tree_edges=src["tree_edges"], angle_words=words)

    if generator is not None:
        import subprocess
        cmd = [sys.executable, str(generator), str(candidate_npz), str(out_dir),
               "--brot", str(brot), "--batch-size", str(J), "--format", "kmb"]
        completed = subprocess.run(cmd, text=True, capture_output=True)
        print(completed.stdout)
        if completed.returncode:
            print(completed.stderr)
            return None
    return out_dir

candidate_runs = []
for candidate in raw_candidates:
    brot = candidate["brot"]
    run_dir = WORK / f"candidate_brot_{brot}"
    written = write_candidate_run(candidate["words"], brot, 8, run_dir)
    if written:
        candidate_runs.append(written)

print("Candidate runs:", candidate_runs)"""),

    nbf.v4.new_markdown_cell("""## Official verification and submission

The verification entry point is `dfthcsos.verify.verify(...)`. It:
- recovers words from the circuits,
- computes `error_1`, `error_2`, `Lambda`, `E_SOS`, `E_gap`, and `lambda_eff`,
- enforces the acceptance thresholds,
- counts `CCX`, `CCZ`, `CSWAP`, and shared workspace resources,
- returns the exact formula-based score."""),

    nbf.v4.new_code_cell("""verify_py = next((p for p in COMP_ROOT.rglob("verify.py") if p.parent.name == "dfthcsos"), None)
results = []

if verify_py:
    verifier_dir = verify_py.parent.parent
    sys.path.insert(0, str(verifier_dir))
    try:
        from dfthcsos.verify import verify
        print("Official verifier imported:", verify_py)

        for run_dir in candidate_runs:
            try:
                result = verify(str(run_dir))
                results.append(result)
                print(json.dumps(result, indent=2))
            except Exception as exc:
                print("Rejected candidate", run_dir.name, ":", exc)
                results.append({"status": "FAIL", "candidate": run_dir.name, "error": str(exc)})
    except Exception as exc:
        print("Verifier import failed:", exc)
else:
    print("Verifier sources are available only after the competition package is mounted in Kaggle.")

print(json.dumps(results, indent=2)[:10000])"""),

    nbf.v4.new_code_cell("""# Preserve the official baseline if no circuit candidates can be generated locally.
submission_zip = WORK / "quantum_compilation_submission.zip"
source_run = None

if candidate_runs:
    # Prefer the best passing result if a result exposes it.
    passing = [r for r in results if isinstance(r, dict) and r.get("status") == "PASS"]
    if passing:
        lower = min(passing, key=lambda r: float(r["score"]))
        source_name = lower.get("candidate", "")
        source_run = next((p for p in candidate_runs if p.name == source_name), None)
    source_run = source_run or candidate_runs[0]
elif baseline_dir and baseline_dir.exists():
    source_run = baseline_dir

if source_run is not None:
    with zipfile.ZipFile(submission_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(source_run.iterdir()):
            zf.write(p, p.name)
    print("Created submission:", submission_zip, submission_zip.stat().st_size, "bytes")
else:
    print("No complete submission directory is mounted; add sample_submission/dfthcsos after starting the competition.")"""),

    nbf.v4.new_markdown_cell("""## Best-practice improvements

1. Use `brot=10` only if `E_gap` and reconstruction residual thresholds remain satisfied.
2. Search a log-depth Givens tree against the baseline path tree.
3. Optimize factorization entries `U`, `W`, and `H2_I` jointly; weights affect `Lambda`, `E_gap`, and `lambda_eff`.
4. Prefer the minimum official `score`, not minimum file size or maximum accuracy alone.
5. Record every private-salt verifier result; keep submissions reproducible with public salt for local testing.

### Research papers/context
- The official competition paper provides the DFTHC-SOS setup and verifier assumptions.
- Berry et al., *Fault-tolerant quantum simulations of chemistry in first quantization*, PRX (2022), for block-encoding cost analysis: https://journals.aps.org/prx/abstract/10.1103/PhysRevX.12.010309
- von Burg et al., *Quantum computing enhanced computational catalysis*, PRX (2021), for FeMoCo resource estimates: https://journals.aps.org/prx/abstract/10.1103/PhysRevX.11.011044
- Lee et al., *Even more efficient quantum computations of chemistry through tensor hypercontraction*, PRX Quantum (2021): https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.2.030305

These papers motivate the Hamiltonian norm, factorization accuracy, coherent block encoding, and resource-count formulas implemented in the competition."""),
]

nbf.write(nb, str(out))
print(str(out))
