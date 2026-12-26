"""
Figure 6.7 (N-sweep variant):
Fixed quadrature order Q, sweep truncation order N,
compute and plot Fourier truncation / quadrature / CUR error components.

All three components are measured in the same Parseval /
absolute L2 (Frobenius) norm.

Outputs (written next to this script):
    Fig_6_7_error_components.csv
    Fig_6_7_error_components.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    proposed_blockwise_CUR,
)
from experiment_utils import (
    DEFAULT_B1,
    DEFAULT_EPS_VAL,
    DEFAULT_ETA_PINV,
    DEFAULT_KAPPA_MAX,
    DEFAULT_KMAX,
    DEFAULT_PINV_ATOL,
    DEFAULT_QUAD_ORDER,
    DEFAULT_REF_ORDER,
    DEFAULT_SIMPSON_POINTS,
    DEFAULT_VAL_ORDER,
    FUNCTIONS,
    construct_full_matrix,
    reference_fourier_matrix,
    save_dataframe,
    validation_errors,
)


# ============================================================
# A. Experimental parameters
# ============================================================

N_VALUES = [8, 12, 16, 24, 32, 40]

QUAD_ORDER = DEFAULT_QUAD_ORDER
REFERENCE_ORDER = DEFAULT_REF_ORDER
VALIDATION_ORDER = DEFAULT_VAL_ORDER
SIMPSON_POINTS = DEFAULT_SIMPSON_POINTS

B_DEFAULT = DEFAULT_B1
ETA_DEFAULT = DEFAULT_ETA_PINV
PINV_ATOL = DEFAULT_PINV_ATOL
EPS_DEFAULT = DEFAULT_EPS_VAL
KAPPA_MAX = DEFAULT_KAPPA_MAX
KMAX = DEFAULT_KMAX

SAVE_FIGURES = True
OUTPUT_DIR = Path(__file__).resolve().parent


def run_proposed(oracle, function_name, N):
    return proposed_blockwise_CUR(
        function_name=function_name,
        N1=N, N2=N,
        b1=B_DEFAULT, b2=B_DEFAULT,
        quadrature_order=QUAD_ORDER,
        validation_order=VALIDATION_ORDER,
        eta_pinv=ETA_DEFAULT,
        pinv_atol=PINV_ATOL,
        eps_val=EPS_DEFAULT,
        kappa_max=KAPPA_MAX,
        Kmax=KMAX,
        verbose=False,
        oracle=oracle,
    )


def compute_error_components():
    records = []

    for name in FUNCTIONS:
        for N in N_VALUES:
            A_ref = reference_fourier_matrix(name, N, N, order=REFERENCE_ORDER)

            oracle = FourierCoefficientOracle(name, QUAD_ORDER)
            info = run_proposed(oracle, name, N)
            Acur_eta = np.asarray(info["Acur"])
            A_Q = construct_full_matrix(oracle, N, N)

            E_trunc_abs, _, _ = validation_errors(
                name, A_ref, N, N, simpson_points=SIMPSON_POINTS
            )
            E_quad = float(np.linalg.norm(A_ref - A_Q, "fro"))
            E_cur = float(np.linalg.norm(A_Q - Acur_eta, "fro"))

            records.append({
                "Function": name,
                "N": N,
                "Fourier truncation": E_trunc_abs,
                "Quadrature": E_quad,
                "CUR": E_cur,
            })

    return pd.DataFrame(records)


def plot_results(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, name in zip(axes.flat, FUNCTIONS):
        sub = df[df["Function"] == name].sort_values("N")

        ax.loglog(sub["N"], sub["Fourier truncation"],
                  marker="o", label="Fourier truncation")
        ax.loglog(sub["N"], sub["Quadrature"],
                  marker="s", label="Quadrature")
        ax.loglog(sub["N"], sub["CUR"],
                  marker="^", label="CUR")

        ax.set_xticks(N_VALUES)
        ax.set_xlabel(r"Truncation order $N_1=N_2=N$")
        ax.set_ylabel(r"Absolute $L^2$ / Frobenius error")
        ax.set_title(f"({name})")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    fig.suptitle(
        "Fig. 6.7. Error components versus truncation order "
        f"(fixed quadrature order $Q = {QUAD_ORDER}$)"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if SAVE_FIGURES:
        fig.savefig(OUTPUT_DIR / "Fig_6_7_error_components.png",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    df = compute_error_components()
    save_dataframe(df, "Fig_6_7_error_components", OUTPUT_DIR, index=False)
    plot_results(df)
    print(f"\nOutputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
