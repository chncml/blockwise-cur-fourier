"""
Table 6.6 driver: numerical verification of the error components of
the proposed blockwise CUR Fourier approximation.

For each test function f we compare

    A_ref      high-order Gauss-Legendre coefficient matrix   (accurate "truth")
    A_Q        Clenshaw-Curtis coefficient matrix              (algorithm's input)
    A_CUR      C G^+ R      with the untruncated numerical G^+
    A_CUR_eta  C G_eta^+ R  with the eta-truncated pseudoinverse

and report the additive error components (all in the normalized L2 /
Parseval Frobenius norm):

    E_trunc   ||f - P_{N1,N2} f||_{L^2}                  (Fourier truncation)
    E_quad    ||A_ref - A_Q||_F                           (quadrature error)
    E_CUR     ||A_Q  - A_CUR||_F                          (CUR / low-rank)
    E_pinv    ||A_CUR - A_CUR_eta||_F                     (pseudoinverse cut)
    E_total   ||A_ref - A_CUR_eta||_F                     (total matrix error)
"""

from pathlib import Path
import numpy as np
import pandas as pd

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    frequency_indices,
    proposed_blockwise_CUR,
    truncated_pseudoinverse,
)
from experiment_utils import (
    DEFAULT_B1,
    DEFAULT_B2,
    DEFAULT_EPS_VAL,
    DEFAULT_ETA_PINV,
    DEFAULT_KAPPA_MAX,
    DEFAULT_KMAX,
    DEFAULT_MAX_ERROR_POINTS,
    DEFAULT_N1,
    DEFAULT_N2,
    DEFAULT_PINV_ATOL,
    DEFAULT_QUAD_ORDER,
    DEFAULT_REF_ORDER,
    DEFAULT_VAL_ORDER,
    FUNCTIONS,
    construct_full_matrix,
    extract_selected_sets,
    reference_fourier_matrix,
    save_dataframe,
    untruncated_numerical_pseudoinverse,
    validation_errors,
)


# ============================================================
# 1. Experimental parameters
# ============================================================

N1 = DEFAULT_N1
N2 = DEFAULT_N2
b1 = DEFAULT_B1
b2 = DEFAULT_B2

eta_pinv = DEFAULT_ETA_PINV
pinv_atol = DEFAULT_PINV_ATOL
eps_val = DEFAULT_EPS_VAL
kappa_max = DEFAULT_KAPPA_MAX
Kmax = DEFAULT_KMAX

quadrature_order = DEFAULT_QUAD_ORDER
validation_order = DEFAULT_VAL_ORDER
reference_order = DEFAULT_REF_ORDER

validation_points = 401
maximum_error_points = DEFAULT_MAX_ERROR_POINTS

OUTPUT_DIR = Path(__file__).resolve().parent


# ============================================================
# 2. CUR approximations with / without eta truncation
# ============================================================

def construct_cur_approximations(AQ, T1, T2, N1, N2, eta, atol=pinv_atol):
    """
    Build the CUR decomposition of ``AQ`` for the selected row/column
    sets and return both the untruncated and eta-truncated reconstructions.
    """
    rows = frequency_indices(T1, N1)
    cols = frequency_indices(T2, N2)

    C = AQ[:, cols]
    R = AQ[rows, :]
    G = AQ[np.ix_(rows, cols)]

    G_pinv_unt = untruncated_numerical_pseudoinverse(G)
    A_CUR = C @ G_pinv_unt @ R

    G_pinv_eta, rank, kappa, _ = truncated_pseudoinverse(G, eta, atol=atol)
    A_CUR_eta = C @ G_pinv_eta @ R

    return A_CUR, A_CUR_eta, rank, kappa


# ============================================================
# 3. Main driver
# ============================================================

def run_table_6_6():
    rows_out = []

    for name in FUNCTIONS:
        print(f"\nProcessing {name} ...")

        # (a) High-order Gauss-Legendre reference
        A_ref = reference_fourier_matrix(name, N1, N2, order=reference_order)

        # (b) Clenshaw-Curtis oracle used by the algorithm
        oracle = FourierCoefficientOracle(name, quadrature_order)

        # Run proposed method first so the oracle cache is populated
        result = proposed_blockwise_CUR(
            function_name=name,
            N1=N1,
            N2=N2,
            b1=b1,
            b2=b2,
            quadrature_order=quadrature_order,
            validation_order=validation_order,
            eta_pinv=eta_pinv,
            pinv_atol=pinv_atol,
            eps_val=eps_val,
            kappa_max=kappa_max,
            Kmax=Kmax,
            verbose=False,
            oracle=oracle,
        )

        T1, T2 = extract_selected_sets(result)
        A_Q = construct_full_matrix(oracle, N1, N2)

        A_CUR, A_CUR_eta, rank, kappa = construct_cur_approximations(
            A_Q, T1, T2, N1, N2, eta_pinv, atol=pinv_atol
        )

        # ---- Error components (normalized L2 / Parseval Frobenius) ----
        E_trunc_abs, _, _ = validation_errors(
            name, A_ref, N1, N2,
            simpson_points=validation_points,
            grid_size=maximum_error_points,
        )
        E_quad = float(np.linalg.norm(A_ref - A_Q, "fro"))
        E_CUR = float(np.linalg.norm(A_Q - A_CUR, "fro"))
        E_pinv = float(np.linalg.norm(A_CUR - A_CUR_eta, "fro"))
        E_total = float(np.linalg.norm(A_ref - A_CUR_eta, "fro"))

        rows_out.append({
            "Function": name,
            "E_trunc": E_trunc_abs,
            "E_quad": E_quad,
            "E_CUR": E_CUR,
            "E_pinv": E_pinv,
            "E_total": E_total,
            "Numerical rank": rank,
            "Retained condition": kappa,
        })

        print(f"  E_trunc = {E_trunc_abs:.4e}")
        print(f"  E_quad  = {E_quad:.4e}")
        print(f"  E_CUR   = {E_CUR:.4e}")
        print(f"  E_pinv  = {E_pinv:.4e}")
        print(f"  E_total = {E_total:.4e}")

    df = pd.DataFrame(rows_out)
    save_dataframe(df, "Table_6_6_error_components", OUTPUT_DIR, index=False)

    print("\nTable 6.6:")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_table_6_6()
