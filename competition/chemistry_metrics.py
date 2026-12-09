"""Numerically score the chemistry data in a three-task archive.

This uses the official DFTHC math package downloaded from Kaggle. It does
not simulate the ANGLE circuits; full acceptance still requires the verifier.
"""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--official-verifiers", type=Path,
        default=Path(__file__).resolve().parent / "official" / "verifiers",
    )
    parser.add_argument("--brot", type=int, default=7)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official_verifiers.resolve()))
    from dfthcsos.scoreinfra.dfthc_math import (
        evaluate_dfthc_angle_words,
        symmetric_from_lower,
    )
    from dfthcsos.scoreinfra.reference import (
        UPPER_ENERGY,
        check_fcidump,
        load_fixed_shifts,
        load_reference,
    )

    with zipfile.ZipFile(args.archive) as archive:
        with np.load(io.BytesIO(archive.read("dfthcsos/submission.npz")), allow_pickle=False) as data:
            w = data["W"].astype(np.float64)
            h2 = data["H2_I"].astype(np.float64)
            words = data["angle_words"].copy()
            edges = data["tree_edges"].copy()
    shifts = load_fixed_shifts()
    S = symmetric_from_lower(shifts["Hsym_lower"], 76).astype(np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    metrics = evaluate_dfthc_angle_words(
        words, w, h2 - w.sum(axis=1), S, beta_1,
        load_reference(check_fcidump()), brot=args.brot,
        tree_edges=edges, energy_upper=UPPER_ENERGY,
    )
    metrics["lambda_h2"] = float(0.25 * np.sum((np.abs(w).sum(axis=1) + np.abs(h2)) ** 2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
