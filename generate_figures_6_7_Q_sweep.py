"""
Figure 6.7 (Q-sweep variant):
Fixed Fourier truncation N, sweep quadrature order Q,
compute and plot Fourier truncation / quadrature / CUR error components.

The three error components are measured in the same Parseval /
absolute L2 (Frobenius) norm.

Outputs (written next to this script):
    Fig_6_7_Q_sweep_error_components.png
    Fig_6_7_Q_sweep_error_components.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    proposed_blockwise_CUR,
    test_function,
    evaluate_fourier_matrix,
)


# ============================================================
# A. Experimental parameters
# ============================================================

FUNCTIONS       = ["f1", "f2", "f3", "f4"]
N_FIXED         = 12
QUAD_ORDERS     = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]

B_DEFAULT       = 2
ETA_DEFAULT     = 1e-10
PINV_ATOL       = 1e-12
EPS_DEFAULT     = 1e-5
KAPPA_MAX       = 1e10
KMAX            = 100
REFERENCE_ORDER = 512
VALIDATION_ORDER = 101
SIMPSON_POINTS  = 501

SAVE_FIGURES = True
OUTPUT_DIR = Path(__file__).resolve().parent


# ============================================================
# B. Small helpers (self-contained, mirror experiment_utils.py)
# ============================================================

def construct_full_matrix(oracle, N1, N2):
    k1 = list(range(-int(N1), int(N1) + 1))
    k2 = list(range(-int(N2), int(N2) + 1))
    if hasattr(oracle, "coefficients_block") and getattr(
        oracle, "use_batch", True
    ):
        return oracle.coefficients_block(k1, k2)
    A = np.empty((len(k1), len(k2)), dtype=complex)
    for i, a in enumerate(k1):
        for j, b in enumerate(k2):
            A[i, j] = oracle.coefficient(a, b)
    return A


def reference_fourier_matrix(name, N1, N2, order=REFERENCE_ORDER):
    oracle = FourierCoefficientOracle(name, order)
    return construct_full_matrix(oracle, N1, N2)


def _simpson_weights(n):
    if n % 2 == 0:
        raise ValueError("Simpson's rule requires an odd number of nodes.")
    x = np.linspace(-np.pi, np.pi, n)
    h = x[1] - x[0]
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return x, w * (h / 3.0)


def validation_errors(name, Acur, N1, N2, simpson_points=SIMPSON_POINTS):
    if simpson_points % 2 == 0:
        simpson_points += 1

    x, wx = _simpson_weights(simpson_points)
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    F = test_function(name, X1, X2)
    F_approx = evaluate_fourier_matrix(Acur, N1, N2, x, x)

    W2d = np.outer(wx, wx) / (2.0 * np.pi) ** 2

    err_sq = float(np.sum(W2d * np.abs(F - F_approx) ** 2))
    fnorm_sq = float(np.sum(W2d * np.abs(F) ** 2))

    abs_err = float(np.sqrt(max(err_sq, 0.0)))
    rel_err = abs_err / max(np.sqrt(max(fnorm_sq, 0.0)), 1e-14)
    return abs_err, rel_err, fnorm_sq


# ============================================================
# C. Run proposed CUR at one Q
# ============================================================

def run_proposed_at_Q(function_name, N, Q):
    oracle = FourierCoefficientOracle(function_name, Q)
    info = proposed_blockwise_CUR(
        function_name=function_name,
        N1=N, N2=N,
        b1=B_DEFAULT, b2=B_DEFAULT,
        quadrature_order=Q,
        validation_order=VALIDATION_ORDER,
        eta_pinv=ETA_DEFAULT,
        pinv_atol=PINV_ATOL,
        eps_val=EPS_DEFAULT,
        kappa_max=KAPPA_MAX,
        Kmax=KMAX,
        verbose=False,
        oracle=oracle,
    )
    return info, oracle


# ============================================================
# D. Compute all error components
# ============================================================

def compute_error_components():
    records = []
    N = N_FIXED

    for name in FUNCTIONS:
        print(f"\n=== Function {name} (N={N}) ===")
        A_ref = reference_fourier_matrix(name, N, N, order=REFERENCE_ORDER)

        E_trunc_abs, _, _ = validation_errors(
            name, A_ref, N, N, simpson_points=SIMPSON_POINTS
        )
        print(f"  Fourier truncation error: {E_trunc_abs:.4e}")

        for Q in QUAD_ORDERS:
            info, oracle = run_proposed_at_Q(name, N, Q)
            Acur_eta = np.asarray(info["Acur"])
            A_Q      = construct_full_matrix(oracle, N, N)

            E_quad = float(np.linalg.norm(A_ref - A_Q,      "fro"))
            E_cur  = float(np.linalg.norm(A_Q   - Acur_eta, "fro"))

            print(f"  Q={Q:4d} | E_quad={E_quad:.4e} | E_cur={E_cur:.4e}")

            records.append({
                "Function":           name,
                "N":                  N,
                "Quadrature_order":   Q,
                "Fourier truncation": E_trunc_abs,
                "Quadrature":         E_quad,
                "CUR":                E_cur,
            })

    return pd.DataFrame(records)


# ============================================================
# E. Plot
# ============================================================

def plot_results(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, name in zip(axes.flat, FUNCTIONS):
        sub = df[df["Function"] == name].sort_values("Quadrature_order")

        ax.loglog(sub["Quadrature_order"], sub["Fourier truncation"],
                  marker="o", linewidth=1.8, label="Fourier truncation")
        ax.loglog(sub["Quadrature_order"], sub["Quadrature"],
                  marker="s", linewidth=1.8, label="Quadrature")
        ax.loglog(sub["Quadrature_order"], sub["CUR"],
                  marker="^", linewidth=1.8, label="CUR")

        ax.set_title(f"({name})", fontsize=13)
        ax.set_xlabel("Quadrature order M", fontsize=11)
        ax.set_ylabel(r"Absolute $L^2$ / Frobenius error", fontsize=11)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)

    fig.tight_layout()
    if SAVE_FIGURES:
        fig.savefig(OUTPUT_DIR / "Fig_6_7_Q_sweep_error_components.png",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# F. Main
# ============================================================

def main():
    df = compute_error_components()
    df.to_csv(OUTPUT_DIR / "Fig_6_7_Q_sweep_error_components.csv",
              index=False)
    plot_results(df)
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
