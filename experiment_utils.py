"""
Shared utilities and unified experimental configuration for Section 6
tables (Tables 6.1–6.6) and figures (Figs. 6.1–6.8).
"""

from pathlib import Path
import numpy as np

try:
    from scipy.linalg import qr as _scipy_qr
except ImportError:
    _scipy_qr = None

try:
    from scipy.special import roots_legendre as _roots_legendre
except ImportError:
    _roots_legendre = None

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    evaluate_fourier_matrix,
    frequency_indices,
    proposed_blockwise_CUR,
    test_function,
    truncated_pseudoinverse,
)


# ============================================================
# 1. Unified default experimental parameters
# ============================================================

FUNCTIONS = ["f1", "f2", "f3", "f4"]

DEFAULT_N1 = 32
DEFAULT_N2 = 32
DEFAULT_B1 = 2
DEFAULT_B2 = 2

DEFAULT_ETA_PINV = 1.0e-10
DEFAULT_PINV_ATOL = 1.0e-12
DEFAULT_EPS_VAL = 1.0e-5
DEFAULT_KAPPA_MAX = 1.0e10
DEFAULT_KMAX = 32

DEFAULT_QUAD_ORDER = 256
DEFAULT_VAL_ORDER = 101
DEFAULT_REF_ORDER = 400
DEFAULT_SIMPSON_POINTS = 201
DEFAULT_MAX_ERROR_POINTS = 60

METHOD_ORDER = [
    "Full Fourier projection",
    "Truncated SVD",
    "QR-pivoted CUR",
    "ACA",
    "Proposed blockwise CUR",
]

SHORT_METHOD_ORDER = [
    "Full Fourier",
    "Truncated SVD",
    "QR-CUR",
    "ACA",
    "Proposed CUR",
]


# ============================================================
# 2. Grid evaluation & coefficient matrices
# ============================================================

def evaluate_on_grid(name, x, y):
    X, Y = np.meshgrid(x, y, indexing="ij")
    return test_function(name, X, Y)


def construct_full_matrix(oracle, N1, N2):
    k1_values = np.arange(-N1, N1 + 1, dtype=int)
    k2_values = np.arange(-N2, N2 + 1, dtype=int)

    if hasattr(oracle, "coefficients_block") and getattr(oracle, "use_batch", True):
        return oracle.coefficients_block(k1_values, k2_values)

    A = np.empty((len(k1_values), len(k2_values)), dtype=complex)
    for i, k1 in enumerate(k1_values):
        for j, k2 in enumerate(k2_values):
            A[i, j] = oracle.coefficient(int(k1), int(k2))
    return A


def reference_fourier_matrix(function_name, N1, N2, order=DEFAULT_REF_ORDER):
    if _roots_legendre is not None:
        z, w = _roots_legendre(order)
    else:
        z, w = np.polynomial.legendre.leggauss(order)

    x = np.pi * z
    wx = np.pi * w

    X, Y = np.meshgrid(x, x, indexing="ij")
    W = np.outer(wx, wx)
    F = test_function(function_name, X, Y)

    k1 = np.arange(-N1, N1 + 1)
    k2 = np.arange(-N2, N2 + 1)

    Ex = np.exp(-1j * np.outer(k1, x))
    Ey = np.exp(-1j * np.outer(k2, x))

    return Ex @ ((W * F) / (2.0 * np.pi) ** 2) @ Ey.T


# ============================================================
# 3. Validation error metrics (independent composite Simpson + Linf)
# ============================================================

def simpson_weights(n, a=-np.pi, b=np.pi):
    if n < 3 or n % 2 != 1:
        raise ValueError("Composite Simpson requires an odd number of nodes >= 3.")
    h = (b - a) / (n - 1)
    w = np.ones(n, dtype=float)
    w[1:-1:2] = 4.0
    w[2:-2:2] = 2.0
    return w * (h / 3.0)


def validation_errors(
    function_name,
    A_approx,
    N1,
    N2,
    simpson_points=DEFAULT_SIMPSON_POINTS,
    grid_size=DEFAULT_MAX_ERROR_POINTS,
    delta_abs=1.0e-15,
):
    x = np.linspace(-np.pi, np.pi, simpson_points)
    w = simpson_weights(simpson_points, -np.pi, np.pi)

    F = evaluate_on_grid(function_name, x, x)
    P = evaluate_fourier_matrix(A_approx, N1, N2, x, x)

    err_sq = np.abs(F - P) ** 2
    fun_sq = np.abs(F) ** 2

    scale = 1.0 / (2.0 * np.pi) ** 2
    integral_err = float(w @ err_sq @ w) * scale
    integral_fun = float(w @ fun_sq @ w) * scale

    E2_abs = float(np.sqrt(max(integral_err, 0.0)))
    norm_f = float(np.sqrt(max(integral_fun, 0.0)))
    E2_rel = float(E2_abs / max(norm_f, delta_abs))

    xv = np.linspace(-np.pi, np.pi, grid_size, endpoint=False)
    Fv = evaluate_on_grid(function_name, xv, xv)
    Pv = evaluate_fourier_matrix(A_approx, N1, N2, xv, xv)
    E_inf = float(np.max(np.abs(Fv - Pv)))

    return E2_abs, E2_rel, E_inf


def relative_frobenius_error(A, A_approx):
    diff_norm = float(np.linalg.norm(A - A_approx, ord="fro"))
    denom = float(np.linalg.norm(A, ord="fro"))
    if not np.isfinite(diff_norm) or not np.isfinite(denom):
        return np.inf
    if denom == 0.0:
        return diff_norm
    return diff_norm / denom


# ============================================================
# 4. Selected-set & counting helpers
# ============================================================

def extract_selected_sets(result):
    if not isinstance(result, dict):
        raise TypeError("proposed_blockwise_CUR must return a dictionary.")

    row_keys = ("T1", "T1_final", "selected_rows", "row_indices", "I1")
    col_keys = ("T2", "T2_final", "selected_columns", "column_indices", "I2")

    T1 = next((result[k] for k in row_keys if k in result), None)
    T2 = next((result[k] for k in col_keys if k in result), None)

    if T1 is None or T2 is None:
        raise KeyError(
            f"Could not extract T1/T2 from result. Expected one of {row_keys} / {col_keys}."
        )

    return np.asarray(T1, dtype=int), np.asarray(T2, dtype=int)


def theoretical_coefficient_count(N1, N2, S1, S2):
    m = 2 * N1 + 1
    n = 2 * N2 + 1
    return m * S2 + n * S1 - S1 * S2


# ============================================================
# 5. Pseudoinverse & baseline low-rank methods
# ============================================================

def untruncated_numerical_pseudoinverse(G):
    U, s, Vh = np.linalg.svd(G, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return np.zeros((G.shape[1], G.shape[0]), dtype=G.dtype)

    tol = max(G.shape) * np.finfo(float).eps * s[0]
    keep = s > tol
    if not np.any(keep):
        return np.zeros((G.shape[1], G.shape[0]), dtype=G.dtype)

    return (Vh[keep, :].conj().T / s[keep]) @ U[:, keep].conj().T


def full_fourier_projection(A):
    return A.copy()


def truncated_svd(A, rank):
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    r = max(1, min(int(rank), len(s)))
    return (U[:, :r] * s[:r]) @ Vh[:r, :]


def _column_pivoted_indices(M, r):
    if _scipy_qr is not None:
        _, _, piv = _scipy_qr(M, mode="economic", pivoting=True)
        return np.asarray(piv[:r], dtype=int)

    A = np.array(M, dtype=complex, copy=True)
    m, n = A.shape
    piv = np.arange(n, dtype=int)
    col_norms_sq = np.sum(np.abs(A) ** 2, axis=0)
    k_max = min(r, m, n)

    for k in range(k_max):
        p = k + int(np.argmax(col_norms_sq[k:]))
        if p != k:
            A[:, [k, p]] = A[:, [p, k]]
            piv[[k, p]] = piv[[p, k]]
            col_norms_sq[[k, p]] = col_norms_sq[[p, k]]

        x = A[k:, k]
        norm_x = np.linalg.norm(x)
        if norm_x == 0.0:
            break

        phase = x[0] / abs(x[0]) if abs(x[0]) > 0.0 else 1.0
        v = x.copy()
        v[0] += phase * norm_x
        v_norm_sq = float(np.vdot(v, v).real)
        if v_norm_sq > 0.0:
            beta = 2.0 / v_norm_sq
            A[k:, k:] -= beta * np.outer(v, v.conj() @ A[k:, k:])

        if k + 1 < m:
            col_norms_sq[k + 1 :] = np.sum(np.abs(A[k + 1 :, k + 1 :]) ** 2, axis=0)

    return piv[:k_max]


def qr_pivoted_cur(A, rank, rcond=1e-12):
    m, n = A.shape
    r = max(1, min(int(rank), m, n))

    col_idx = _column_pivoted_indices(A, r)
    row_idx = _column_pivoted_indices(A.conj().T, r)

    C = A[:, col_idx]
    R = A[row_idx, :]
    G = A[np.ix_(row_idx, col_idx)]

    G_pinv = np.linalg.pinv(G, rcond=rcond)
    return np.linalg.multi_dot([C, G_pinv, R])


def adaptive_cross_approximation(A, rank, tol=1e-12):
    m, n = A.shape
    r_max = max(1, min(int(rank), m, n))
    residual = A.copy()
    U = np.zeros((m, r_max), dtype=complex)
    V = np.zeros((r_max, n), dtype=complex)

    scale = max(float(np.linalg.norm(A, ord="fro")), 1.0)
    actual_rank = 0

    for k in range(r_max):
        i, j = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
        pivot = residual[i, j]
        if abs(pivot) <= tol * scale:
            break

        u = residual[:, j].copy()
        v = residual[i, :].copy() / pivot
        U[:, k] = u
        V[k, :] = v
        residual -= np.outer(u, v)
        actual_rank += 1

    if actual_rank == 0:
        return np.zeros_like(A, dtype=complex)
    return U[:, :actual_rank] @ V[:actual_rank, :]


# ============================================================
# 6. Output persistence helper
# ============================================================

def save_dataframe(df, stem, output_dir, index=False):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{stem}.csv"
    df.to_csv(csv_path, index=index)
    print(f"CSV written: {csv_path}")

    xlsx_path = out_dir / f"{stem}.xlsx"
    try:
        df.to_excel(xlsx_path, index=index)
        print(f"XLSX written: {xlsx_path}")
    except (ImportError, ModuleNotFoundError):
        print(
            f"Skipping XLSX export for {stem} (openpyxl not installed). "
            "Install openpyxl to enable Excel output."
        )
    except Exception as exc:
        print(f"[warning] Could not write {xlsx_path}: {exc}")
