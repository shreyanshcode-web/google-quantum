"""Compare published FeMoCo costs at a requested numerical margin in Hartree.

Catalog values are discovery aids. Only the full verifier can check a candidate
against the angle circuits, fixed shifts, and exact normalization.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from dfthcsos import verify


def min_margin(error1, error2, gap):
    """Smallest distance to either residual limit or the energy gap floor."""
    return min(verify.ERROR_1_THRESHOLD - error1, verify.ERROR_2_THRESHOLD - error2,
               gap - verify.E_GAP_FLOOR)


def shortlist(rows, minimum, *, max_error_mha=None):
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Expected a finite nonnegative margin in Hartree")
    if max_error_mha is not None and (not math.isfinite(max_error_mha) or max_error_mha < 0):
        raise ValueError("Expected a finite nonnegative residual limit in mHa")
    candidates = {}
    for row in rows:
        if row["task"] != "chemistry" or row["local_score_tier"] != "local official verifier, default salt":
            continue
        try:
            cost, one, two, gap, lam = map(float, (row["local_task_score"], row["error_1_mHa"],
                                                   row["error_2_mHa"], row["E_gap"], row["Lambda"]))
        except (TypeError, ValueError):
            continue
        if (not all(map(math.isfinite, (cost, one, two, gap, lam))) or min(one, two) < 0
                or cost <= 0 or lam <= verify.LAMBDA_FLOOR or not verify.E_GAP_FLOOR < gap <= 2 * lam):
            continue
        if max_error_mha is not None and max(one, two) > max_error_mha:
            continue
        margin = min_margin(one / 1000, two / 1000, gap)
        key = row["factorization_sha256"]
        if not key or margin < minimum:
            continue
        # A single weight file can be paired with several different loaders.
        candidate = dict(cost=cost, margin_Ha=margin, id=row["sha12"], sha256=key,
                         file=row["factorization_path"], source=row["source_notebook_url"])
        if key not in candidates or cost < candidates[key]["cost"]:
            candidates[key] = candidate
    return sorted(candidates.values(), key=lambda x: (x["cost"], -x["margin_Ha"], x["id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--margin", type=float, nargs="+", default=[0, 9.9e-10, 1.4e-9, 9.9e-8])
    parser.add_argument("--max-error-mha", type=float,
                        help="Additional ceiling on each chemistry residual in millihartree")
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for floor in args.margin:
        picks = shortlist(rows, floor, max_error_mha=args.max_error_mha)
        result = dict(minimum_Ha=floor, unique_fits=len(picks), best=picks[:1])
        if args.max_error_mha is not None:
            result["max_error_mHa"] = args.max_error_mha
        print(json.dumps(result))


if __name__ == "__main__":
    main()
