from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

nb.cells = [
    nbf.v4.new_markdown_cell("""# Official Inverse-Square-Root Baseline

This notebook packages the competition's unchanged official `invsqrt.kmb` sample.

The submission contract reported by the scorer is:

- Exactly one circuit file.
- Filename must be exactly `invsqrt.kmb` or `invsqrt.kmx`.
- `submission.zip` must contain that file directly, without nested directories."""),
    nbf.v4.new_code_cell("""import zipfile
from pathlib import Path

COMP = Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation")
source = COMP / "sample_submission" / "invsqrt.kmb"
assert COMP.exists(), f"Competition mount missing: {COMP}"
assert source.exists(), f"Official sample missing: {source}"

print("Source:", source)
print("Source size:", source.stat().st_size)"""),
    nbf.v4.new_code_cell("""output = Path("/kaggle/working/submission.zip")
if output.exists():
    output.unlink()

with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.write(source, arcname="invsqrt.kmb")

with zipfile.ZipFile(output, "r") as archive:
    names = archive.namelist()
    assert archive.testzip() is None
    assert names == ["invsqrt.kmb"], names
    print("ZIP members:", names)

print("submission.zip size:", output.stat().st_size)
print("submission.zip ready:", output)"""),
]

out = Path(__file__).resolve().parent / "google_quantum_ai_invsqrt_baseline.ipynb"
nbf.write(nb, str(out))
print(out)
