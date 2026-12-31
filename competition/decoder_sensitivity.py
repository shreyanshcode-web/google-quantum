"""Estimate scores from decoder receipts before deciding whether to submit."""
import argparse
import json
from pathlib import Path

from math import isfinite
from dqi import verify_submission_dqi as dq


def score_scenarios(best, target, reference, candidate, extra_errors=3):
    """Project sensitivity at fixed non-decoder costs. Does not predict Kaggle inputs."""
    if not (isfinite(best) and isfinite(target) and target >= best > 0):
        raise ValueError('Expected positive best and target >= best')
    for receipt in (reference, candidate):
        if (receipt['status'] != 'PASS' or receipt['verified_shots'] != 102400
                or receipt['log2_delta'] != -128):
            raise ValueError('Expected a full passing DQI report with default confidence')
    if not 0 <= extra_errors <= 20:
        raise ValueError('Use between 0 and 20 additional errors')
    table = []
    for errors in range(extra_errors + 1):
        eps = dq.clopper_pearson_upper_bound(errors, candidate['verified_shots'])
        unit = dq.repetition_overhead(eps) * candidate['num_qubits'] ** 2
        cost = unit * candidate['toffoli_count']
        projected = best * (reference['score'] / cost) ** (1 / 3)
        limit = reference['score'] * (best / target) ** 3 / unit
        table.append(dict(errors=errors, estimated_score=projected,
                          change=projected-best,
                          extra_saving_needed=max(0., candidate['toffoli_count']-limit)))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="DQI report for the best entry")
    parser.add_argument("candidate", type=Path, help="DQI report for the candidate")
    parser.add_argument("--best", type=float, required=True)
    parser.add_argument("--target", type=float, required=True)
    args = parser.parse_args()
    reference, candidate = (json.loads(p.read_text(encoding="utf-8"))
                            for p in (args.reference, args.candidate))
    print("Errors   Estimated score    Change    Extra mean Toffolis to save")
    for row in score_scenarios(args.best, args.target, reference, candidate):
        print(f"{row['errors']:6d}   {row['estimated_score']:15.5f}   "
              f"{row['change']:+.5f}   {row['extra_saving_needed']:10.2f}")


if __name__ == "__main__":
    main()
