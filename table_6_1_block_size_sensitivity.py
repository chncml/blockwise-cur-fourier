"""
Table 6.1 driver: sensitivity of the proposed blockwise CUR algorithm
to the row/column block sizes (b1, b2).
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    proposed_blockwise_CUR,
)
from experiment_utils import (
    DEFAULT_EPS_VAL,
    DEFAULT_ETA_PINV,
    DEFAULT_KAPPA_MAX,
    DEFAULT_KMAX,
    DEFAULT_N1,
    DEFAULT_N2,
    DEFAULT_PINV_ATOL,
    DEFAULT_QUAD_ORDER,
    DEFAULT_VAL_ORDER,
    FUNCTIONS,
    save_dataframe,
    theoretical_coefficient_count,
)


# ============================================================
# 1. Fixed experimental parameters
# ============================================================

N1 = DEFAULT_N1
N2 = DEFAULT_N2

eta_pinv = DEFAULT_ETA_PINV
pinv_atol = DEFAULT_PINV_ATOL
eps_val = DEFAULT_EPS_VAL
kappa_max = DEFAULT_KAPPA_MAX
Kmax = DEFAULT_KMAX

quadrature_order = DEFAULT_QUAD_ORDER
validation_order = DEFAULT_VAL_ORDER

test_functions = list(FUNCTIONS)

block_sizes = [
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 4),
    (2, 4),
]

m_full = 2 * N1 + 1
n_full = 2 * N2 + 1
N_full = m_full * n_full

OUTPUT_DIR = Path(__file__).resolve().parent


def coefficient_savings(N_int):
    return 100.0 * (1.0 - N_int / N_full)


def _finite_or_none(x):
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    return xf if np.isfinite(xf) else None


# ============================================================
# 2. Run one experiment
# ============================================================

def run_one_case(function_name, b1, b2):
    oracle = FourierCoefficientOracle(
        function_name=function_name,
        quadrature_order=quadrature_order,
    )

    start = time.perf_counter()
    result = proposed_blockwise_CUR(
        function_name=function_name,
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
    total_time = time.perf_counter() - start

    T1 = set(result["T1"])
    T2 = set(result["T2"])
    S1, S2 = len(T1), len(T2)

    actual_count = oracle.number_of_integrals
    theoretical_count = theoretical_coefficient_count(N1, N2, S1, S2)
    cache_overhead = actual_count - theoretical_count

    info = result.get("info") or {}

    return {
        "Function": function_name,
        "Block_Size": f"({b1},{b2})",
        "b1": b1,
        "b2": b2,
        "Selected_Rows": S1,
        "Selected_Columns": S2,
        "Numerical_Rank": result.get("numerical_rank", info.get("numerical_rank", np.nan)),
        "Validation_Residual": result.get("validation_residual", info.get("validation_residual", np.nan)),
        "Iterations": result.get("iterations", info.get("iteration", np.nan)),
        "Theoretical_Coefficients": theoretical_count,
        "Actual_Unique_Coefficients": actual_count,
        "Cache_Overhead": cache_overhead,
        "Coefficient_Savings_Percent": coefficient_savings(actual_count),
        "Theoretical_Savings_Percent": coefficient_savings(theoretical_count),
        "Retained_Condition_Number": result.get("retained_condition_number", info.get("retained_condition", np.nan)),
        "Time_Seconds": total_time,
        "Converged": bool(result.get("converged", info.get("converged", False))),
    }


# ============================================================
# 3. Main driver
# ============================================================

def main():
    records = []

    for fname in test_functions:
        print("\n" + "=" * 60)
        print(f"Test function: {fname}")
        print("=" * 60)

        for b1, b2 in block_sizes:
            print(f"\nBlock size = ({b1},{b2})")
            row = run_one_case(fname, b1, b2)
            records.append(row)

            r = _finite_or_none(row["Validation_Residual"])
            print(f"  Selected rows/columns: {row['Selected_Rows']}/{row['Selected_Columns']}")
            print(f"  Numerical rank: {row['Numerical_Rank']}")
            print(f"  Validation residual: {r:.4e}" if r is not None else "  Validation residual: unavailable")
            print(f"  Iterations: {row['Iterations']}")
            print(
                f"  Unique coefficients evaluated: {row['Actual_Unique_Coefficients']} "
                f"(theoretical cross: {row['Theoretical_Coefficients']}, "
                f"cache overhead: {row['Cache_Overhead']})"
            )
            print(f"  Coefficient savings: {row['Coefficient_Savings_Percent']:.2f}%")
            print(f"  Time: {row['Time_Seconds']:.4f} seconds")

    df = pd.DataFrame(records)[
        [
            "Function",
            "Block_Size",
            "Selected_Rows",
            "Selected_Columns",
            "Numerical_Rank",
            "Validation_Residual",
            "Iterations",
            "Actual_Unique_Coefficients",
            "Coefficient_Savings_Percent",
            "Retained_Condition_Number",
            "Time_Seconds",
            "Converged",
        ]
    ]

    print("\n" + "=" * 90)
    print("Table 6.1. Sensitivity of the proposed algorithm to block sizes")
    print("=" * 90)
    print(df.to_string(index=False))

    save_dataframe(df, "Table_6_1_block_size_sensitivity", OUTPUT_DIR, index=False)
    return df


if __name__ == "__main__":
    main()
