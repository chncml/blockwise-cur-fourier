"""
Table 6.3 driver: sensitivity of the proposed blockwise CUR algorithm
to the validation tolerance ``eps_val``.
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
    DEFAULT_B1,
    DEFAULT_B2,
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
)


# ============================================================
# 1. Fixed parameters
# ============================================================

N1 = DEFAULT_N1
N2 = DEFAULT_N2
b1 = DEFAULT_B1
b2 = DEFAULT_B2

eta_pinv = DEFAULT_ETA_PINV
pinv_atol = DEFAULT_PINV_ATOL
kappa_max = DEFAULT_KAPPA_MAX
Kmax = DEFAULT_KMAX

quadrature_order = DEFAULT_QUAD_ORDER
validation_order = DEFAULT_VAL_ORDER

eps_values = [
    1.0e-3,
    1.0e-4,
    1.0e-5,
    1.0e-6,
]

test_functions = list(FUNCTIONS)
OUTPUT_DIR = Path(__file__).resolve().parent


# ============================================================
# 2. Run one experiment
# ============================================================

def run_experiment(function_name, eps_val):
    t0 = time.perf_counter()
    oracle = FourierCoefficientOracle(
        function_name=function_name,
        quadrature_order=quadrature_order,
    )
    t_oracle = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = proposed_blockwise_CUR(
        oracle=oracle,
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
    )
    elapsed_time = time.perf_counter() - t0

    coefficient_count = oracle.number_of_integrals
    info = result.get("info", {})

    return {
        "Function": function_name,
        "Epsilon_val": f"{eps_val:.0e}",
        "Epsilon_float": eps_val,
        "Validation_Residual": info.get("validation_residual", np.nan),
        "Numerical_Rank": info.get("numerical_rank", np.nan),
        "Retained_Condition_Number": info.get("retained_condition", np.nan),
        "Iterations": info.get("iteration", np.nan),
        "Selected_Rows": info.get("number_rows", np.nan),
        "Selected_Columns": info.get("number_columns", np.nan),
        "Coefficient_Evaluations": coefficient_count,
        "Full_Coefficient_Count": info.get(
            "full_coefficient_count",
            (2 * N1 + 1) * (2 * N2 + 1),
        ),
        "Integral_Saving_Percent": info.get("integral_saving_percent", np.nan),
        "Converged": info.get("converged", False),
        "Oracle_Time_Seconds": t_oracle,
        "CUR_Time_Seconds": elapsed_time,
        "Total_Time_Seconds": t_oracle + elapsed_time,
        "_history": info.get("history", []),
    }


# ============================================================
# 3. Main driver
# ============================================================

def main():
    records = []

    for fname in test_functions:
        print("\n" + "=" * 70)
        print(f"Test function: {fname}")
        print("=" * 70)

        for eps in eps_values:
            print(f"\nRunning epsilon_val = {eps:.0e}")
            row = run_experiment(fname, eps)
            records.append(row)

            print("  Validation residual:", row["Validation_Residual"])
            print("  Numerical rank:", row["Numerical_Rank"])
            print("  Iterations:", row["Iterations"])
            print("  Selected rows / cols:", row["Selected_Rows"], "/", row["Selected_Columns"])
            print("  Coefficient evaluations:", row["Coefficient_Evaluations"])
            print("  Integral saving (%):", f"{row['Integral_Saving_Percent']:.2f}")
            print("  Oracle time:", f"{row['Oracle_Time_Seconds']:.4f} s")
            print("  CUR time:", f"{row['CUR_Time_Seconds']:.4f} s")
            print("  Converged:", row["Converged"])

    df_full = pd.DataFrame(records)
    columns = [
        "Function",
        "Epsilon_val",
        "Validation_Residual",
        "Numerical_Rank",
        "Retained_Condition_Number",
        "Iterations",
        "Selected_Rows",
        "Selected_Columns",
        "Coefficient_Evaluations",
        "Full_Coefficient_Count",
        "Integral_Saving_Percent",
        "Converged",
        "Oracle_Time_Seconds",
        "CUR_Time_Seconds",
        "Total_Time_Seconds",
    ]
    df = df_full[columns]

    print("\n" + "=" * 100)
    print("Table 6.3: Sensitivity to the validation tolerance eps_val")
    print("=" * 100)
    print(df.to_string(index=False))

    save_dataframe(df, "Table_6_3_validation_tolerance", OUTPUT_DIR, index=False)

    summary = (
        df_full.groupby("Epsilon_float")
        .agg({
            "Validation_Residual": "mean",
            "Numerical_Rank": "mean",
            "Iterations": "mean",
            "Coefficient_Evaluations": "mean",
            "Integral_Saving_Percent": "mean",
            "Total_Time_Seconds": "mean",
            "Converged": "mean",
        })
        .reset_index()
        .rename(columns={"Epsilon_float": "Epsilon_val"})
    )

    print("\nAverage results over all test functions:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4e}"))

    save_dataframe(
        summary,
        "Table_6_3_validation_tolerance_summary",
        OUTPUT_DIR,
        index=False,
    )

    return df, summary


if __name__ == "__main__":
    main()
