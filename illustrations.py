"""Small educational illustrations of equations in the recovered RAVEN record.

These are new, standalone mathematical reimplementations for a presentation.
They do not load MRI, checkpoints, labels, or a RAVEN provider, and they perform
no inference, training, calibration, or clinical assessment. Synthetic outputs
are illustrations, not new RAVEN experimental results. NumPy is the only
dependency.
"""

from __future__ import annotations

import operator

import numpy as np


def _finite_array(value, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numeric values.") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def _unit_scalar(value, name: str) -> float:
    array = _finite_array(value, name)
    if array.ndim != 0 or not 0.0 <= float(array) <= 1.0:
        raise ValueError(f"{name} must be a scalar in [0, 1].")
    return float(array)


def fractional_pool_weights(n: int, bins: int = 4) -> np.ndarray:
    """Return equal-volume integration weights of shape ``(bins, n)``.

    Each input cell occupies [i, i+1]. A weight is its overlap length with
    an output bin, divided by bin width. Rows sum to one; column sums are
    bins/n, so averaging the output preserves the input mean. This is not
    integer-window adaptive pooling, anatomical registration, or recovery
    of information already discarded by an encoder.
    """
    n = _positive_integer(n, "n")
    bins = _positive_integer(bins, "bins")
    edges = np.linspace(0.0, float(n), bins + 1)
    cells = np.arange(n, dtype=np.float64)
    left = np.maximum(edges[:-1, None], cells[None, :])
    right = np.minimum(edges[1:, None], cells[None, :] + 1.0)
    return np.maximum(right - left, 0.0) / (n / bins)


def haar_basis() -> np.ndarray:
    """Return the documented orthonormal 64-by-64 tensor-product basis.

    Rows use lexicographic (k_z, k_y, k_x) order, with x changing fastest.
    Index zero is global. Rows with all three indices < 2 span the global
    plus seven coarse components; the remaining 56 rows contain finer
    detail. This basis acts on an already-pooled 4-by-4-by-4 lattice.
    Orthogonality does not imply statistical or biological independence.
    """
    a = 1.0 / np.sqrt(2.0)
    h = np.array(
        [[0.5, 0.5, 0.5, 0.5],
         [0.5, 0.5, -0.5, -0.5],
         [a, -a, 0.0, 0.0],
         [0.0, 0.0, a, -a]],
        dtype=np.float64,
    )
    return np.kron(np.kron(h, h), h)


def haar_decompose(cube4x4x4) -> np.ndarray:
    """Return 64 raw orthonormal coefficients; the first is 8 * mean(cube).

    Coefficients are not divided by eight here. The historical readout
    applied that separate scaling so its global feature equaled the mean.
    """
    cube = _finite_array(cube4x4x4, "cube4x4x4")
    if cube.shape != (4, 4, 4):
        raise ValueError("cube4x4x4 must have shape (4, 4, 4).")
    return haar_basis() @ cube.reshape(64)


def haar_reconstruct(coeffs, level: str = "full") -> np.ndarray:
    """Reconstruct the full, coarse, or global orthogonal projection.

    ``coarse`` keeps all eight basis rows whose three axis indices are
    less than two. ``global`` keeps only index zero. Projections discard
    detail; their visible differences are not measured lesion-detection
    effects, denoising benefits, or a source-image reconstruction claim.
    """
    values = _finite_array(coeffs, "coeffs")
    if values.shape != (64,):
        raise ValueError("coeffs must have shape (64,).")
    if level not in ("full", "coarse", "global"):
        raise ValueError("level must be 'full', 'coarse', or 'global'.")
    selected = values.copy()
    if level == "global":
        selected[1:] = 0.0
    elif level == "coarse":
        indices = np.indices((4, 4, 4)).reshape(3, 64)
        selected[~np.all(indices < 2, axis=0)] = 0.0
    return (haar_basis().T @ selected).reshape(4, 4, 4)


def synthetic_pattern(kind: str = "localized") -> np.ndarray:
    """Return a fixed, unitless synthetic lattice, never a patient image."""
    cube = np.full((4, 4, 4), 0.1, dtype=np.float64)
    if kind == "localized":
        cube[1, 2, 2] = 1.0
    elif kind == "two_regions":
        cube[:2, :2, :2] = 0.85
        cube[2:, 2:, 2:] = 0.55
    elif kind == "diffuse":
        z, y, x = np.indices((4, 4, 4), dtype=np.float64)
        cube = 0.2 + 0.6 * (z + y + x) / 9.0
    else:
        raise ValueError("kind must be 'localized', 'two_regions', or 'diffuse'.")
    return cube


def huber_loss(errors, delta: float):
    """Return elementwise standard Huber loss with positive ``delta``.

    This shows a loss shape only. It does not implement RAVEN's observed-
    support masks, visible-only normalization, streaming denominator, or
    optimizer. Reconstruction loss is not a pathology-performance score.
    """
    errors = _finite_array(errors, "errors")
    scale = _finite_array(delta, "delta")
    if scale.ndim != 0 or float(scale) <= 0.0:
        raise ValueError("delta must be a finite positive scalar.")
    delta = float(scale)
    absolute = np.abs(errors)
    quadratic = np.minimum(absolute, delta)
    # Avoid squaring large errors that belong to the linear branch.
    with np.errstate(over="ignore", invalid="ignore"):
        result = 0.5 * quadratic**2 + delta * (absolute - quadratic)
    if not np.all(np.isfinite(result)):
        raise ValueError("Huber loss exceeds float64 range; use smaller inputs.")
    return float(result) if result.ndim == 0 else result


def pairwise_auc(positive_scores, negative_scores) -> tuple[float, np.ndarray]:
    """Return binary ranking AUC and the positive-by-negative credit matrix.

    A win receives 1, a tie 1/2, and a loss 0. Scores need not be calibrated
    probabilities. With either class absent, AUC is NaN and the correctly
    shaped empty matrix is retained: no undefined result becomes a zero.
    This single-target illustration is not a twelve-target evaluation.
    """
    positive = _finite_array(positive_scores, "positive_scores")
    negative = _finite_array(negative_scores, "negative_scores")
    if positive.ndim != 1 or negative.ndim != 1:
        raise ValueError("Both score inputs must be one-dimensional.")
    credit = (positive[:, None] > negative[None, :]).astype(np.float64)
    credit += 0.5 * (positive[:, None] == negative[None, :])
    auc = float(credit.mean()) if credit.size else float("nan")
    return auc, credit


def evidence_states(relevance, assessability, ambiguity, joint4) -> dict[str, float]:
    """Illustrate the A2 shadow six-state mass map, not clinical probabilities.

    ``joint4`` is [j00, j10, j01, j11] for neither, positive-only,
    negative-only, and both. It must already be nonnegative and sum to
    one; the function never silently normalizes invalid inputs. All three
    scalar axes must be known in [0,1]. UNKNOWN cannot be replaced with
    zero. Algebraic normalization does not establish learned semantics,
    calibration, adoption, or any of RAVEN's twelve MRI target scores.
    """
    r = _unit_scalar(relevance, "relevance")
    a = _unit_scalar(assessability, "assessability")
    u = _unit_scalar(ambiguity, "ambiguity")
    joint = _finite_array(joint4, "joint4")
    if joint.shape != (4,) or np.any(joint < 0.0) or np.any(joint > 1.0):
        raise ValueError("joint4 must contain four masses in [0, 1].")
    if not np.isclose(joint.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("joint4 must sum to one.")
    j00, j10, j01, j11 = joint
    resolved = r * a * (1.0 - u)
    return {
        "UNRELATED": 1.0 - r,
        "UNASSESSABLE": r * (1.0 - a),
        "UNCERTAIN": r * a * u + resolved * float(j00),
        "DEFINITE_POSITIVE": resolved * float(j10),
        "DEFINITE_NEGATIVE": resolved * float(j01),
        "BOTH_DEFINITE": resolved * float(j11),
    }


def pair_interactions(vshapeRxJ, gammashapeR) -> dict[str, object]:
    """Illustrate one target's low-rank pair terms and half-pair allocation.

    Inputs v[R,J] and gamma[R] may be signed. Only j<k terms are included.
    ``allocation`` splits each pair equally between its endpoints and
    does not include additive main effects. This is a declared algebraic
    accounting convention, not a unique anatomical or causal explanation.
    """
    v = _finite_array(vshapeRxJ, "vshapeRxJ")
    gamma = _finite_array(gammashapeR, "gammashapeR")
    if v.ndim != 2 or min(v.shape) < 1:
        raise ValueError("vshapeRxJ must have shape (R, J) with R, J >= 1.")
    if gamma.shape != (v.shape[0],):
        raise ValueError("gammashapeR must have shape (R,) matching v.")
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.triu(np.einsum("r,rj,rk->jk", gamma, v, v), k=1)
        direct_sum = float(matrix.sum())
        factorized_sum = float(
            0.5 * np.dot(gamma, v.sum(axis=1)**2 - np.sum(v**2, axis=1))
        )
        allocation = 0.5 * (matrix.sum(axis=0) + matrix.sum(axis=1))
    if not (np.all(np.isfinite(matrix)) and np.isfinite(direct_sum)
            and np.isfinite(factorized_sum) and np.all(np.isfinite(allocation))):
        raise ValueError("Interaction arithmetic exceeds float64 range.")
    return {
        "pair_matrix": matrix,
        "direct_sum": direct_sum,
        "factorized_sum": factorized_sum,
        "allocation": allocation,
    }
