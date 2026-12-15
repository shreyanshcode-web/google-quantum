"""Verifier-aligned numerical screens for the three quantum benchmarks.

These screens rank research hypotheses. They do not replace the official
kickmix circuit verifiers or certify a Kaggle submission.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


MAX_X = 3_133_452
REF_COST = {
    "invsqrt": 2076774.233715282,
    "dqi": 24439463583672.93,
    "dfthcsos": 3355599588.3155375,
}


def dqi_upper(k: int, n: int, log2_delta: float = -128.0) -> float:
    """One-sided Clopper-Pearson bound, following the official DQI verifier."""
    if n <= 0 or not 0 <= k <= n or not math.isfinite(log2_delta) or log2_delta > 0:
        raise ValueError("Expected n > 0, 0 <= k <= n and log2_delta <= 0")
    if k == n or log2_delta == 0:
        return 1.0 if k == n else k / n
    log_delta = log2_delta * math.log(2)
    if k == 0:
        return -math.expm1(log_delta / n)
    j = np.arange(k + 1, dtype=np.float64)
    log_comb = np.r_[0.0, np.cumsum(np.log(n - j[1:] + 1.0) - np.log(j[1:]))]

    def log_tail(p: float) -> float:
        terms = log_comb + j * math.log(p) + (n - j) * math.log1p(-p)
        top = float(terms.max())
        return top + math.log(float(np.exp(terms - top).sum()))

    lo = k / n if log_tail(k / n) >= log_delta else 0.0
    hi = 1.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if log_tail(mid) > log_delta:
            lo = mid
        else:
            hi = mid
    return hi


def dqi_repetition(eps: float) -> float:
    if not 0 <= eps < 1 / 16:
        return math.inf
    return math.log(2) / -math.log(0.5 + 2 * math.sqrt(eps))


def confidence_screen() -> list[dict]:
    rows = []
    for shots in (1_000, 10_000, 102_400):
        for errors in (0, 1, 2, 5, 10):
            upper = dqi_upper(errors, shots)
            rows.append({
                "shots": shots,
                "errors": errors,
                "empirical_rate": errors / shots,
                "upper_128_bit": upper,
                "repetition_factor": dqi_repetition(upper) if upper < 1 / 16 else None,
                "below_error_ceiling": upper < 1 / 16,
                "official_shot_count": shots == 102_400,
            })
    return rows


def score_target(current: float, target: float, inverse_cost: float,
                 dqi_mean_toffolis: float, chemistry_cost: float) -> dict:
    """Calculate individual resource savings at a fixed geometric-mean score target."""
    values = (current, target, inverse_cost, dqi_mean_toffolis, chemistry_cost)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Scores and task costs must be finite and positive")
    reduction = max(0.0, -math.expm1(3 * math.log(current / target)))
    zero_errors = dqi_repetition(dqi_upper(0, 102_400))
    one_error = dqi_repetition(dqi_upper(1, 102_400))
    return {
        "current_score": current,
        "target_score": target,
        "relative_cost_reduction_if_only_one_task_changes": reduction,
        "inverse_cost_reduction": inverse_cost * reduction,
        "dqi_mean_toffoli_reduction_at_fixed_width_and_error_count": dqi_mean_toffolis * reduction,
        "chemistry_cost_reduction": chemistry_cost * reduction,
        "target_score_if_dqi_errors_increase_from_zero_to_one": target * (zero_errors / one_error) ** (1 / 3),
    }


def coefficients(a: float, b: float, degree: int, method: str, bits: int) -> np.ndarray:
    nodes = np.cos(np.pi * (np.arange(128) + 0.5) / 128)
    m = (a + b) / 2 + (b - a) / 2 * nodes
    target = 1 / np.sqrt(m)
    vand = np.polynomial.chebyshev.chebvander(nodes, degree)
    if method == "least_squares":
        result = np.linalg.lstsq(vand, target, rcond=None)[0]
    else:
        # Minimize the largest relative error on the design grid.
        weighted = vand * np.sqrt(m)[:, None]
        matrix = np.vstack((np.c_[weighted, -np.ones(len(nodes))],
                            np.c_[-weighted, -np.ones(len(nodes))]))
        rhs = np.r_[np.ones(len(nodes)), -np.ones(len(nodes))]
        objective = np.r_[np.zeros(degree + 1), 1.0]
        fit = linprog(objective, A_ub=matrix, b_ub=rhs,
                      bounds=[(None, None)] * (degree + 1) + [(0, None)], method="highs")
        if not fit.success:
            raise RuntimeError(f"Minimax fit failed: {fit.message}")
        result = fit.x[:-1]
    return np.round(result * (1 << bits)) / (1 << bits)


def invsqrt_screen(max_x: int = MAX_X, chunk: int = 100_000) -> list[dict]:
    """Optimistic numerical screen; no reversible arithmetic or phase synthesis."""
    rows = []
    for method in ("least_squares", "minimax_grid"):
        for segments in (1, 2, 4, 8, 16):
            for degree in (1, 2, 3):
                edges = np.linspace(1.0, 4.0, segments + 1)
                coeff = [coefficients(a, b, degree, method, 28)
                         for a, b in zip(edges[:-1], edges[1:])]
                worst = np.zeros(3)
                failures = np.zeros(3, dtype=np.int64)
                for start in range(1, max_x + 1, chunk):
                    x = np.arange(start, min(start + chunk, max_x + 1), dtype=np.float64)
                    exponent = (np.floor(np.log2(x)).astype(np.int64) // 2)
                    mantissa = x / np.exp2(2 * exponent)
                    segment = np.minimum(np.searchsorted(edges, mantissa, side="right") - 1,
                                         segments - 1)
                    y = np.empty_like(x)
                    for j, c in enumerate(coeff):
                        mask = segment == j
                        if mask.any():
                            t = (2 * mantissa[mask] - edges[j] - edges[j + 1]) / (edges[j + 1] - edges[j])
                            y[mask] = np.polynomial.chebyshev.chebval(t, c)
                    for step in range(3):
                        phase = np.ldexp(y, -exponent)
                        exact = 1 / np.sqrt(x)
                        tolerance = np.ldexp(exact, -24)
                        # Circular phase distance in turns, as the verifier uses mod 1.
                        distance = np.abs((phase - exact + 0.5) % 1.0 - 0.5)
                        ratio = distance / tolerance
                        worst[step] = max(worst[step], float(ratio.max()))
                        failures[step] += int(np.count_nonzero(ratio > 1))
                        y = y * (1.5 - 0.5 * mantissa * y * y)
                for step in range(3):
                    rows.append({
                        "method": method, "segments": segments, "degree": degree,
                        "newton_steps": step, "coefficient_count": segments * (degree + 1),
                        "max_phase_error_over_tolerance": float(worst[step]),
                        "phase_failures": int(failures[step]),
                        "passes_optimistic_numerics": bool(failures[step] == 0),
                    })
    return rows


def chemistry_screen(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as z:
        with np.load(io.BytesIO(z.read("dfthcsos/submission.npz")), allow_pickle=False) as data:
            shape = tuple(map(int, data["W"].shape))
            words = tuple(map(int, data["angle_words"].shape)) if "angle_words" in data else None
        members = z.namelist()
    summary = {"shape_RBC": shape, "angle_words_shape": words,
               "angle_circuits": sum(n.startswith("dfthcsos/angle_k_") for n in members),
               "address_count": 76 + shape[0] * shape[1]}
    if words is None:
        return dict(summary, numerical_pass=None, metrics=None,
                    limitation="The optional angle_words array is absent; recover words by simulating the ANGLE circuits with the official verifier.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    process = subprocess.run([sys.executable, str(Path(__file__).with_name("chemistry_metrics.py")),
                              str(archive.resolve())], capture_output=True, text=True, env=env)
    if process.returncode:
        raise RuntimeError(process.stderr[-1200:] or process.stdout[-1200:])
    metrics = json.loads(process.stdout)
    if any(isinstance(v, float) and not math.isfinite(v) for v in metrics.values()):
        return dict(summary, numerical_pass=False, metrics={
            key: (value if not isinstance(value, float) or math.isfinite(value) else None)
            for key, value in metrics.items()}, limitation="Nonfinite official numerical metric")
    metrics["margin_error_1"] = 0.02 - metrics["error_1"]
    metrics["margin_error_2"] = 0.02 - metrics["error_2"]
    metrics["margin_E_gap"] = metrics["E_gap"] - 3.914898
    return dict(summary, metrics=metrics,
                numerical_pass=(metrics["margin_error_1"] >= 0 and
                                metrics["margin_error_2"] >= 0 and
                                metrics["margin_E_gap"] > 0 and metrics["Lambda"] > 49 and
                                bool(metrics["gap_in_domain"])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--screen-invsqrt", action="store_true")
    parser.add_argument("--max-x", type=int, default=MAX_X)
    parser.add_argument("--score-target", type=float, nargs=5,
                        metavar=("CURRENT", "TARGET", "INVERSE_COST", "DQI_MEAN_T", "CHEMISTRY_COST"),
                        help="calculate the savings needed to reach a target leaderboard score")
    args = parser.parse_args()
    if not 1 <= args.max_x <= MAX_X:
        parser.error(f"--max-x must be between 1 and {MAX_X}")
    report = {"scope": "numerical research screens, not circuit verification",
              "dqi_confidence": confidence_screen(), "reference_costs": REF_COST}
    if args.score_target:
        try:
            report["score_target"] = score_target(*args.score_target)
        except ValueError as error:
            parser.error(str(error))
    if args.archive:
        report["chemistry"] = chemistry_screen(args.archive)
    if args.screen_invsqrt:
        report["invsqrt_screen_max_x"] = args.max_x
        report["invsqrt_full_domain"] = args.max_x == MAX_X
        report["invsqrt"] = invsqrt_screen(args.max_x)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
