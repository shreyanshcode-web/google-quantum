from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

nb.cells = [
    nbf.v4.new_markdown_cell("""# Official Baseline Verification

This version intentionally contains no ML optimization. It first proves that the official Kaggle baseline passes, then packages the unchanged 10-circuit submission as `submission.zip`.

The score is:

```text
score = lambda_eff * T_total * Q_total
lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))
```

Lower is better. The expected baseline score from the official README is `3355599588.3155365`."""),
    nbf.v4.new_code_cell("""import sys, json, zipfile
from pathlib import Path
import numpy as np

COMP = Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation")
assert COMP.exists(), f"Competition mount missing: {COMP}"

baseline = COMP / "sample_submission" / "dfthcsos"
submission_npz = baseline / "submission.npz"
angle_files = sorted(baseline.glob("angle_k_*.kmb"))
print("baseline:", baseline)
print("angle files:", len(angle_files))
assert submission_npz.exists()
assert len(angle_files) == 10

with np.load(submission_npz, allow_pickle=False) as data:
    print("submission keys:", data.files)
    print("U shape:", data["U"].shape, "W shape:", data["W"].shape)
    print("angle_words shape:", data["angle_words"].shape)
    print("tree_edges shape:", data["tree_edges"].shape)"""),
    nbf.v4.new_code_cell("""# Verify the baseline with the official packages shipped in the competition data.
verifier_dir = COMP / "verifiers"
kickmix_dir = COMP / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(0, str(verifier_dir))

import kickmix
assert hasattr(kickmix, "Circuit"), "Official kickmix.Circuit is unavailable"
print("kickmix module:", kickmix.__file__)

from dfthcsos.verify import verify

result = verify(str(baseline))
print(json.dumps(result, indent=2))

assert result["status"] == "PASS"
assert np.isfinite(result["score"])
assert result["lambda_eff"] > 0
print("Baseline verified successfully:", result["score"])"""),
    nbf.v4.new_code_cell("""# Package the exact verified baseline files into the required submission filename.
output = Path("/kaggle/working/submission.zip")
if output.exists():
    output.unlink()

with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.write(submission_npz, submission_npz.name)
    for angle_file in angle_files:
        archive.write(angle_file, angle_file.name)

with zipfile.ZipFile(output, "r") as archive:
    bad = archive.testzip()
    names = archive.namelist()
    print("submission.zip bad member:", bad)
    print("submission.zip members:", names)
    assert bad is None
    assert "submission.npz" in names
    assert len([n for n in names if n.startswith("angle_k_") and n.endswith(".kmb")]) == 10

print("submission.zip size:", output.stat().st_size)
print("submission.zip ready:", output)"""),
    nbf.v4.new_markdown_cell("""## Model and Open Code workflow

Once the baseline is green:
1. Keep the baseline as a control submission.
2. Use `/Data` for official starter baselines and research examples.
3. Open `/Code` for community implementations, but do not copy hidden solutions.
4. Use `/Model` only for third-party challenge-relevant pretrained models if permitted by rules.
5. Compare only candidates verified by the official `verify(...)` entry point."""),
]

out = Path(__file__).resolve().parent / "google_quantum_ai_baseline.ipynb"
nbf.write(nb, str(out))
print(out)
