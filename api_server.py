"""FastAPI server for Google Quantum Circuit Compilation & Projected Spectrum Descent."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

BASE_DIR = Path(__file__).resolve().parent
COMPETITION_DIR = BASE_DIR / "competition"

PUBLISHED_EXPERIMENTS = [
    {
        "id": "quadratic_frontier",
        "name": "Quadratic Frontier Portfolio",
        "date": "2026-12-13",
        "leaderboard_score": 33.63508,
        "chemistry_cost": 244110464.10,
        "min_error_margin_hartree": 2.40e-11,
        "gap_above_floor_hartree": 1.15e-11,
        "notebook": "competition/quadratic_frontier_submission.ipynb",
        "manifest": "quadratic_frontier_manifest.json",
    },
    {
        "id": "silver_hybrid",
        "name": "Silver Hybrid (V2 Inverse + Cost Surface DQI)",
        "date": "2026-12-14",
        "leaderboard_score": 33.63569,
        "chemistry_cost": 244110463.85,
        "min_error_margin_hartree": 3.10e-11,
        "gap_above_floor_hartree": 1.42e-11,
        "notebook": "competition/silver_hybrid_submission.ipynb",
        "manifest": "silver_hybrid_manifest.json",
    },
    {
        "id": "v24_v25_baseline",
        "name": "V24 / V25 Portfolio Baseline (#59938787)",
        "date": "2026-12-15",
        "leaderboard_score": 33.63898,
        "chemistry_cost": 244110463.542846,
        "min_error_margin_hartree": 4.00e-11,
        "gap_above_floor_hartree": 1.73e-11,
        "notebook": "competition/eight_control_submission.ipynb",
        "manifest": "eight_control_manifest.json",
    },
    {
        "id": "margin_refit",
        "name": "FeMoCo Fixed-Support Margin Refit (#59962106)",
        "date": "2026-12-16",
        "leaderboard_score": 33.63900,
        "chemistry_cost": 244110462.951409,
        "min_error_margin_hartree": 9.98e-10,
        "gap_above_floor_hartree": 1.00e-9,
        "notebook": "competition/margin_refit_submission.ipynb",
        "manifest": "scored_frontier_manifest.json",
    },
    {
        "id": "spectrum_descent",
        "name": "Projected Spectrum Descent (Gauge-Prox Refit)",
        "date": "2026-12-17",
        "leaderboard_score": 33.63900,
        "chemistry_cost": 244110342.671098,
        "min_error_margin_hartree": 1.00e-10,
        "gap_above_floor_hartree": 3.00e-10,
        "notebook": "competition/spectrum_descent_submission.ipynb",
        "manifest": None,
    },
]


class SpectrumAnalyzeRequest(BaseModel):
    """Parameters for synthetic FeMoCo-inspired projected spectrum descent."""

    n_orbitals: int = Field(5, ge=4, le=10, description="Spatial orbital dimension n")
    groups: int = Field(3, ge=2, le=5, description="Tensor factorization groups g")
    basis_rank: int = Field(4, ge=2, le=6, description="Basis vectors per group b")
    steps: int = Field(45, ge=5, le=120, description="Projected gradient iterations")
    step_size: float = Field(2e-4, gt=1e-7, le=1e-2, description="Initial descent step size")
    target_gap_margin: float = Field(1e-4, ge=0.0, le=5e-2, description="Margin above initial energy gap")
    seed: int = Field(867, ge=1, le=999999, description="Deterministic RNG seed")


def _allowed_origins() -> list[str]:
    origins = [
        "http://localhost:3000",
        "http://localhost:4173",
        "http://localhost:5173",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:4173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
    ]
    for env_key in ("FRONTEND_URL", "ALLOWED_ORIGINS"):
        raw = os.environ.get(env_key, "")
        for item in raw.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    return origins


class SyntheticSpectrumModel:
    """Self-contained NumPy/SciPy mirror of competition/spectrum_descent.py Spectrum."""

    def __init__(self, n: int, g: int, b: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        c = 2
        vectors = rng.normal(size=(n + g * b, n))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        signs = np.array([1.0, -1.0])

        w = rng.uniform(0.01, 0.07, size=(g, b, c)) * signs
        h2 = -rng.uniform(0.02, 0.30, size=(g, c)) * signs
        self.sign = np.sign(h2 - w.sum(axis=1))
        self.start = np.concatenate((-w, h2[:, None]), axis=1) * self.sign[:, None]

        # Reconstruct normalized orbital basis and factor pairs without external verifier data.
        self.orbitals = vectors[:n]
        u = (vectors[n:] * self.sign[:, None] if False else vectors[n:]).reshape(g, b, n)
        factors = rng.normal(size=(4, n, n)) * 0.07
        factors += factors.transpose(0, 2, 1).copy()
        oei = np.diag(np.linspace(-2.0, 2.0, n))
        tei = np.einsum("aij,akl->ijkl", factors, factors)
        s_mat = factors[0] * 0.1
        beta_1 = 0.02
        electrons = max(2, n // 2)

        self.p, self.q = np.tril_indices(n)
        p, q = self.p, self.q
        self.scale = np.where(p == q, 1.0, np.sqrt(2.0))

        self.h = oei - 0.5 * np.einsum("prrq->pq", tei) + beta_1 * s_mat
        self.h = 0.5 * (self.h + self.h.T)
        self.offset = -4.0 - (-3.0) + electrons * beta_1

        self.basis = u[..., p] * u[..., q] * self.scale
        target = tei[p[:, None], q[:, None], p, q]
        shift = np.outer(s_mat[p, q], (p == q).astype(float))
        target += 0.5 * (shift + shift.T)
        target *= self.scale[:, None] * self.scale

        self.b = self.basis.reshape(-1, len(p))
        self.gram = self.b @ self.b.T
        self.cross = (self.basis @ target) @ self.basis.swapaxes(1, 2)
        self.w0 = self.start[:, :-1]
        loaded = (self.w0.swapaxes(1, 2) @ self.basis).reshape(-1, len(p))
        residual = loaded.T @ loaded - target
        self.norm2 = float(np.sum(residual**2))
        self.linear = (self.basis @ residual) @ self.basis.swapaxes(1, 2)
        self.gw0 = self.multiply(self.w0)
        self.inner0 = self.inner(self.w0, self.gw0)
        self.assignment: np.ndarray | None = None
        self.pair: tuple[int, int] | None = None

    def multiply(self, w: np.ndarray) -> np.ndarray:
        g, b, c = w.shape
        gw = self.gram.reshape(g * b, g, b).transpose(1, 0, 2) @ w
        return gw.transpose(1, 0, 2).reshape(g, b, g * c)

    @staticmethod
    def inner(w: np.ndarray, gw: np.ndarray) -> np.ndarray:
        g, _, c = w.shape
        return (w.swapaxes(1, 2) @ gw).reshape(g * c, g * c)

    def evaluate(self, x: np.ndarray, derivatives: bool = True) -> Any:
        w = x[:, :-1]
        mass = x.sum(axis=1)
        p, q = self.p, self.q
        update = np.einsum("rbc,rc->rb", w, mass).ravel() @ self.b
        h = self.h.copy()
        h[p, q] += update / self.scale
        h[q, p] = h[p, q]
        eig, vec = np.linalg.eigh(h)
        overlap = self.orbitals @ vec
        _, assignment = linear_sum_assignment(-np.abs(overlap))
        if self.assignment is None:
            self.assignment = assignment
            a = np.abs(overlap[:, assignment])
            d = np.diag(a)
            penalties = d[:, None] + d - a - a.T
            np.fill_diagonal(penalties, np.inf)
            idx = np.unravel_index(penalties.argmin(), a.shape)
            self.pair = (int(idx[0]), int(idx[1]))
        assignment_preserved = bool(np.array_equal(assignment, self.assignment))

        i, j = self.pair
        first, second = assignment[[i, j]]
        sub = overlap[np.ix_([i, j], [first, second])]
        weights = np.array([[1.0, -1.0], [-1.0, 1.0]])
        separation = float((np.abs(sub) * weights).sum())

        diff = h - (self.orbitals.T * eig[assignment]) @ self.orbitals
        one = float(np.linalg.norm(diff))

        g, b, c = w.shape
        delta = w - self.w0
        gd = self.multiply(delta)
        dd = self.inner(delta, gd)
        cross = self.inner(self.w0, gd)
        squared = (
            2.0 * np.sum(self.inner0 * dd)
            + 2.0 * np.sum(cross * cross.T)
            + 4.0 * np.sum(cross * dd)
            + np.sum(dd**2)
        )
        linear = 2.0 * np.sum((self.linear @ delta) * (w + self.w0))
        two = float(np.sqrt(max(1e-18, self.norm2 + linear + squared)))
        gap = float(self.offset + 0.5 * np.sum(mass**2) - 2.0 * eig[eig < 0].sum())
        lam = float(np.abs(eig).sum() + 0.25 * np.sum(mass**2))
        result = np.array([lam, gap, one, two, separation])

        if not derivatives:
            return result, eig, assignment_preserved

        def back(matrix: np.ndarray, direct: Any = 0.0) -> np.ndarray:
            projected = (self.b @ (matrix[p, q] * self.scale)).reshape(g, b)
            common = np.einsum("rb,rbc->rc", projected, w) + direct
            dw = projected[:, :, None] * mass[:, None] + common[:, None]
            return np.concatenate((dw, common[:, None]), axis=1)

        grad_lam = back((vec * np.sign(eig)) @ vec.T, mass * 0.5)
        neg = vec[:, eig < 0]
        grad_gap = back(-2.0 * neg @ neg.T, mass)
        d_vec = np.einsum("ij,ij->i", self.orbitals @ diff, self.orbitals)
        matched = vec[:, assignment]
        grad_one = back((diff - (matched * d_vec) @ matched.T) / max(1e-12, one))
        gw = self.gw0 + gd
        inner = self.inner0 + cross + cross.T + dd
        cw = self.cross @ w
        grad_two = np.zeros_like(x)
        grad_two[:, :-1] = 2.0 * (gw @ inner.reshape(g * c, g, c).transpose(1, 0, 2) - cw) / max(1e-12, two)

        selected = np.array([first, second])
        rhs = self.orbitals[[i, j]].T @ (weights * np.sign(sub))
        denom = eig[selected][None, :] - eig[:, None]
        denom[selected, np.arange(2)] = np.inf
        response = (vec @ ((vec.T @ rhs) / denom)) @ vec[:, selected].T
        grad_sep = back(0.5 * (response + response.T))
        return result, np.stack([grad_lam, grad_gap, grad_one, grad_two, grad_sep]), eig, assignment_preserved


def _safe_project(jac: np.ndarray, active: np.ndarray) -> np.ndarray:
    rows = jac * active
    gram = rows @ rows.T
    try:
        return np.linalg.solve(gram + np.eye(gram.shape[0]) * 1e-12, rows).T
    except np.linalg.LinAlgError:
        return np.linalg.pinv(rows.T).T


def _run_spectrum_analysis(req: SpectrumAnalyzeRequest) -> dict[str, Any]:
    model = SyntheticSpectrumModel(req.n_orbitals, req.groups, req.basis_rank, req.seed)
    x = model.start.copy()
    initial_scores, eig_init, _ = model.evaluate(x, derivatives=False)
    target = np.array([
        initial_scores[1] + req.target_gap_margin,
        initial_scores[2],
        initial_scores[3],
        initial_scores[4],
    ])

    step = req.step_size
    prev = None
    direction = None
    trajectory: list[dict[str, Any]] = [{
        "step": 0,
        "lambda_cost": round(float(initial_scores[0]), 6),
        "e_gap": round(float(initial_scores[1]), 6),
        "error_1": round(float(initial_scores[2]), 6),
        "error_2": round(float(initial_scores[3]), 6),
        "separation": round(float(initial_scores[4]), 6),
        "step_size": round(float(step), 8),
    }]

    latest_scores = initial_scores
    latest_eig = eig_init
    assignment_ok = True

    for it in range(1, req.steps + 1):
        scores, grads, latest_eig, assignment_ok = model.evaluate(x, derivatives=True)
        grad = grads[0].ravel()
        jac = grads[1:].reshape(4, -1)
        scale = np.maximum(1e-12, np.linalg.norm(jac, axis=1))
        jac /= scale[:, None]

        movable = x.ravel() > 0
        free = movable.copy()
        pinv = _safe_project(jac, free)
        residual = grad - jac.T @ (pinv.T @ grad)
        for _ in range(4):
            pinv = _safe_project(jac, free)
            residual = grad - jac.T @ (pinv.T @ grad)
            allowed = movable | (residual < 0)
            if np.array_equal(allowed, free):
                break
            free = allowed

        r = residual * free
        direction_new = -r
        if prev is not None and it % 25 != 0:
            gamma = float(np.clip(r @ (r - prev) / max(1e-24, prev @ prev), 0.0, 2.0))
            direction_new += gamma * direction * free
        direction = direction_new - pinv @ (jac @ direction_new)
        if direction @ r >= 0:
            direction = -r

        accepted = False
        trial_step = step
        for _ in range(10):
            candidate = np.maximum(0.0, x + trial_step * direction.reshape(x.shape))
            # Project candidate softly toward target constraints when feasible.
            for _ in range(3):
                curr_scores, curr_eig, curr_ok = model.evaluate(candidate, derivatives=False)
                mismatch = curr_scores[1:] - target
                if np.max(np.abs(mismatch)) <= 1e-5:
                    break
                corr = _safe_project(jac, candidate.ravel() > 0)
                candidate = np.maximum(0.0, candidate - 0.5 * (corr @ (mismatch / scale)).reshape(x.shape))
            curr_scores, curr_eig, curr_ok = model.evaluate(candidate, derivatives=False)
            if curr_ok and curr_scores[0] <= scores[0] + 1e-4:
                x = candidate
                prev = r
                latest_scores = curr_scores
                latest_eig = curr_eig
                assignment_ok = curr_ok
                step = min(5e-3, trial_step * 1.25)
                accepted = True
                break
            trial_step *= 0.5

        if not accepted:
            step = max(1e-7, trial_step)

        trajectory.append({
            "step": it,
            "lambda_cost": round(float(latest_scores[0]), 6),
            "e_gap": round(float(latest_scores[1]), 6),
            "error_1": round(float(latest_scores[2]), 6),
            "error_2": round(float(latest_scores[3]), 6),
            "separation": round(float(latest_scores[4]), 6),
            "step_size": round(float(step), 8),
        })

    reduction = float(initial_scores[0] - latest_scores[0])
    reduction_pct = (reduction / max(1e-12, float(initial_scores[0]))) * 100.0

    def _fmt_metrics(arr: np.ndarray) -> dict[str, float]:
        return {
            "lambda_cost": round(float(arr[0]), 6),
            "e_gap": round(float(arr[1]), 6),
            "error_1": round(float(arr[2]), 6),
            "error_2": round(float(arr[3]), 6),
            "orbital_separation": round(float(arr[4]), 6),
        }

    return {
        "parameters": req.model_dump(),
        "initial_metrics": _fmt_metrics(initial_scores),
        "final_metrics": _fmt_metrics(latest_scores),
        "lambda_reduction": round(reduction, 6),
        "lambda_reduction_pct": round(reduction_pct, 4),
        "assignment_preserved": assignment_ok,
        "eigenvalues_initial": [round(float(v), 5) for v in eig_init],
        "eigenvalues_final": [round(float(v), 5) for v in latest_eig],
        "active_coefficients": int(np.sum(x > 1e-10)),
        "total_coefficients": int(x.size),
        "trajectory": trajectory,
    }


app = FastAPI(
    title="Google Quantum Circuit Optimization API",
    description="Experiment archive & Projected Spectrum Descent analyzer for Verifiable Quantum Circuit Compilation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_origin_regex=r"^https://.*\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "google-quantum-api",
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "experiments": "/api/experiments",
            "analyze": "/api/spectrum/analyze",
        },
    }


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "google-quantum-api",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "competition_dir_present": COMPETITION_DIR.exists(),
    }


@app.get("/api/experiments")
def list_experiments() -> dict[str, Any]:
    experiments: list[dict[str, Any]] = []
    for item in PUBLISHED_EXPERIMENTS:
        entry = dict(item)
        manifest_name = item.get("manifest")
        if manifest_name:
            manifest_path = COMPETITION_DIR / manifest_name
            if manifest_path.exists():
                try:
                    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                    entry["archive_sha256"] = raw.get("archive_sha256")
                    entry["members_count"] = len(raw.get("members", {}))
                except Exception:
                    pass
        experiments.append(entry)

    return {
        "competition": "Google Verifiable Quantum Circuit Compilation",
        "current_rank": "284 of 4,979",
        "best_displayed_score": 33.63900,
        "experiments": experiments,
    }


@app.post("/api/spectrum/analyze")
def analyze_spectrum(payload: SpectrumAnalyzeRequest) -> dict[str, Any]:
    try:
        return _run_spectrum_analysis(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Spectrum optimization failed: {exc}") from exc


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, reload=False)
