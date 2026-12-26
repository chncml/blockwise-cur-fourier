"""
Table 6.2 driver: sensitivity of the proposed CUR algorithm to the
pseudoinverse truncation threshold ``eta_pinv``.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    construct_cross,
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
    DEFAULT_N1,
    DEFAULT_N2,
    DEFAULT_PINV_ATOL,
    DEFAULT_QUAD_ORDER,
    DEFAULT_SIMPSON_POINTS,
    DEFAULT_VAL_ORDER,
    FUNCTIONS,
    construct_full_matrix,
    extract_selected_sets,
    relative_frobenius_error,
    save_dataframe,
    validation_errors,
)


# ============================================================
# 1. Experimental parameters
# ============================================================

N1 = DEFAULT_N1
N2 = DEFAULT_N2
b1 = DEFAULT_B1
b2 = DEFAULT_B2

quadrature_order = DEFAULT_QUAD_ORDER
validation_order = DEFAULT_VAL_ORDER
simpson_points = DEFAULT_SIMPSON_POINTS

eta_list = [
    1e-14,
    1e-12,
    1e-10,
    1e-8,
    1e-6,
    1e-4,
]
sweep_atol = 0.0

functions = list(FUNCTIONS)
OUTPUT_DIR = Path(__file__).resolve().parent


# ============================================================
# 2. Sensitivity experiment (one function)
# ============================================================

def run_pinv_sensitivity(function_name):
    print("\n" + "=" * 70)
    print(f"Function: {function_name}")
    print("=" * 70)

    oracle = FourierCoefficientOracle(function_name, quadrature_order)

    base_res = proposed_blockwise_CUR(
        function_name=function_name,
        N1=N1,
        N2=N2,
        b1=b1,
        b2=b2,
        quadrature_order=quadrature_order,
        validation_order=validation_order,
        eta_pinv=DEFAULT_ETA_PINV,
        pinv_atol=DEFAULT_PINV_ATOL,
        eps_val=DEFAULT_EPS_VAL,
        kappa_max=DEFAULT_KAPPA_MAX,
        Kmax=DEFAULT_KMAX,
        verbose=False,
        oracle=oracle,
    )

    T1, T2 = extract_selected_sets(base_res)
    print(f"Frozen |T1|={len(T1)}, |T2|={len(T2)}")

    C, R = construct_cross(oracle, N1, N2, T1, T2)
    I1 = frequency_indices(T1, N1)
    I2 = frequency_indices(T2, N2)

    G_from_C = C[I1, :]
    G_from_R = R[:, I2]
    if not np.allclose(G_from_C, G_from_R, rtol=1e-10, atol=1e-12):
        raise RuntimeError("Inconsistent core matrix: C[I1, :] != R[:, I2].")
    G = G_from_C

    A = construct_full_matrix(oracle, N1, N2)

    results = []
    for eta in eta_list:
        G_pinv, rank, kappa_ret, _ = truncated_pseudoinverse(
            G, eta, atol=sweep_atol
        )
        Acur = np.linalg.multi_dot([C, G_pinv, R])

        _, E2, _ = validation_errors(
            function_name,
            Acur,
            N1,
            N2,
            simpson_points=simpson_points,
        )
        EA = relative_frobenius_error(A, Acur)

        results.append(
            {
                "Function": function_name,
                "eta_pinv": eta,
                "Selected rows": len(T1),
                "Selected columns": len(T2),
                "E2": E2,
                "EA": EA,
                "Numerical rank": rank,
                "Retained condition number": kappa_ret,
            }
        )

        E2_str = f"{E2:.6e}" if np.isfinite(E2) else "N/A"
        EA_str = f"{EA:.6e}" if np.isfinite(EA) else "N/A"
        kappa_str = f"{kappa_ret:.6e}" if np.isfinite(kappa_ret) else "N/A"

        print(
            f"eta={eta:.0e} | "
            f"E2={E2_str} | "
            f"EA={EA_str} | "
            f"rank={rank:3d} | "
            f"kappa={kappa_str}"
        )

    return results


# ============================================================
# 3. Main driver
# ============================================================

def main():
    all_results = []
    for name in functions:
        all_results.extend(run_pinv_sensitivity(name))

    df = pd.DataFrame(all_results)[
        [
            "Function",
            "eta_pinv",
            "Selected rows",
            "Selected columns",
            "E2",
            "EA",
            "Numerical rank",
            "Retained condition number",
        ]
    ]

    print("\nTable 6.2: Sensitivity to pseudoinverse truncation")
    print(df.to_string(index=False))

    save_dataframe(df, "Table_6_2_pinv_sensitivity", OUTPUT_DIR, index=False)
    return df


if __name__ == "__main__":
    main()
