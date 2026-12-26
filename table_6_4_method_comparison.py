"""
Table 6.4 driver: accuracy comparison of the proposed blockwise CUR
against matrix-based low-rank approximations.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    proposed_blockwise_CUR,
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
    DEFAULT_SIMPSON_POINTS,
    DEFAULT_VAL_ORDER,
    FUNCTIONS,
    METHOD_ORDER,
    adaptive_cross_approximation,
    construct_full_matrix,
    full_fourier_projection,
    qr_pivoted_cur,
    relative_frobenius_error,
    save_dataframe,
    truncated_svd,
    validation_errors,
)

OUTPUT_DIR = Path(__file__).resolve().parent


def run_proposed_method(
    function_name,
    oracle,
    N1,
    N2,
    b1,
    b2,
    eta_pinv,
    eps_val,
    kappa_max,
    Kmax,
    quadrature_order,
    validation_order,
):
    result = proposed_blockwise_CUR(
        function_name=function_name,
        N1=N1,
        N2=N2,
        b1=b1,
        b2=b2,
        quadrature_order=quadrature_order,
        validation_order=validation_order,
        eta_pinv=eta_pinv,
        pinv_atol=DEFAULT_PINV_ATOL,
        eps_val=eps_val,
        kappa_max=kappa_max,
        Kmax=Kmax,
        verbose=False,
        oracle=oracle,
    )
    return np.asarray(result["Acur"]), result


def run_table_6_4():
    N1 = DEFAULT_N1
    N2 = DEFAULT_N2
    b1 = DEFAULT_B1
    b2 = DEFAULT_B2

    eta_pinv = DEFAULT_ETA_PINV
    eps_val = DEFAULT_EPS_VAL
    kappa_max = DEFAULT_KAPPA_MAX
    Kmax = DEFAULT_KMAX

    quadrature_order = DEFAULT_QUAD_ORDER
    validation_order = DEFAULT_VAL_ORDER
    simpson_points = DEFAULT_SIMPSON_POINTS
    grid_size = DEFAULT_MAX_ERROR_POINTS

    rows = []

    for name in FUNCTIONS:
        print(f"\nProcessing {name} ...")

        oracle = FourierCoefficientOracle(
            function_name=name,
            quadrature_order=quadrature_order,
        )

        A_proposed, proposed_info = run_proposed_method(
            function_name=name,
            oracle=oracle,
            N1=N1,
            N2=N2,
            b1=b1,
            b2=b2,
            eta_pinv=eta_pinv,
            eps_val=eps_val,
            kappa_max=kappa_max,
            Kmax=Kmax,
            quadrature_order=quadrature_order,
            validation_order=validation_order,
        )

        A = construct_full_matrix(oracle, N1, N2)

        rank = int(proposed_info.get("numerical_rank", 0))
        if rank < 1:
            rank = min(10, min(A.shape))
        rank = max(1, min(rank, min(A.shape)))

        approximations = {
            "Full Fourier projection": full_fourier_projection(A),
            "Truncated SVD": truncated_svd(A, rank),
            "QR-pivoted CUR": qr_pivoted_cur(A, rank, rcond=1e-12),
            "ACA": adaptive_cross_approximation(A, rank, tol=1e-12),
            "Proposed blockwise CUR": A_proposed,
        }

        for method in METHOD_ORDER:
            A_method = approximations[method]

            _, E2, Einf = validation_errors(
                function_name=name,
                A_approx=A_method,
                N1=N1,
                N2=N2,
                simpson_points=simpson_points,
                grid_size=grid_size,
            )
            EA = relative_frobenius_error(A, A_method)

            reported_rank = (
                min(A.shape)
                if method == "Full Fourier projection"
                else rank
            )

            rows.append(
                {
                    "Function": name,
                    "Method": method,
                    "Target rank": reported_rank,
                    "Relative L2 error E2": E2,
                    "Maximum error Einf": Einf,
                    "Coefficient error EA": EA,
                }
            )

            print(
                f"  {method:26s} "
                f"E2={E2:.4e}, "
                f"Einf={Einf:.4e}, "
                f"EA={EA:.4e}"
            )

    df = pd.DataFrame(rows)
    save_dataframe(df, "Table_6_4_detailed", OUTPUT_DIR, index=False)

    summary = df.pivot(
        index="Function",
        columns="Method",
        values=[
            "Relative L2 error E2",
            "Maximum error Einf",
            "Coefficient error EA",
        ],
    ).reindex(columns=METHOD_ORDER, level=1)

    save_dataframe(summary, "Table_6_4_summary", OUTPUT_DIR, index=True)

    print("\nDetailed results:")
    print(df.to_string(index=False))

    print("\nSummary table:")
    print(summary)

    return df, summary


if __name__ == "__main__":
    run_table_6_4()
