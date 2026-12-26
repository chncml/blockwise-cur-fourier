"""
Table 6.5 driver: efficiency of the proposed blockwise CUR relative
to a full Fourier projection.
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
    construct_full_matrix,
    extract_selected_sets,
    save_dataframe,
    theoretical_coefficient_count,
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
num_repeats = 10

BYTES_PER_COMPLEX = np.dtype(np.complex128).itemsize
OUTPUT_DIR = Path(__file__).resolve().parent


def make_oracle(function_name):
    return FourierCoefficientOracle(
        function_name=function_name,
        quadrature_order=quadrature_order,
        use_batch=False,
    )


def run_proposed(function_name):
    oracle = make_oracle(function_name)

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
    elapsed = time.perf_counter() - start

    T1, T2 = extract_selected_sets(result)
    S1, S2 = len(T1), len(T2)

    return {
        "time": elapsed,
        "S1": S1,
        "S2": S2,
        "theoretical_count": theoretical_coefficient_count(N1, N2, S1, S2),
        "actual_count": oracle.number_of_integrals,
        "result": result,
    }


def run_full_projection(function_name):
    oracle = make_oracle(function_name)

    start = time.perf_counter()
    A = construct_full_matrix(oracle, N1, N2)
    elapsed = time.perf_counter() - start

    return {
        "time": elapsed,
        "actual_count": oracle.number_of_integrals,
        "matrix": A,
    }


def storage_estimates(S1, S2):
    m = 2 * N1 + 1
    n = 2 * N2 + 1

    proposed_entries = m * S2 + S1 * n + S1 * S2
    full_entries = m * n

    proposed_MB = proposed_entries * BYTES_PER_COMPLEX / (1024 ** 2)
    full_MB = full_entries * BYTES_PER_COMPLEX / (1024 ** 2)
    storage_savings = 100.0 * (1.0 - proposed_entries / full_entries)

    return proposed_MB, full_MB, storage_savings


def run_table_6_5():
    rows = []
    full_count = (2 * N1 + 1) * (2 * N2 + 1)

    for name in FUNCTIONS:
        print(f"\nRunning efficiency experiment for {name}")

        _ = run_proposed(name)
        _ = run_full_projection(name)

        proposed_times = []
        proposed_counts = []
        theoretical_counts = []
        selected_rows = []
        selected_columns = []

        full_times = []
        full_counts = []

        for _ in range(num_repeats):
            p = run_proposed(name)
            proposed_times.append(p["time"])
            proposed_counts.append(p["actual_count"])
            theoretical_counts.append(p["theoretical_count"])
            selected_rows.append(p["S1"])
            selected_columns.append(p["S2"])

            q = run_full_projection(name)
            full_times.append(q["time"])
            full_counts.append(q["actual_count"])

        assert len(set(proposed_counts)) == 1, (
            "Proposed-method coefficient count varied across repeats."
        )
        assert len(set(full_counts)) == 1, (
            "Full-projection coefficient count varied across repeats."
        )

        t_proposed = float(np.median(proposed_times))
        t_full = float(np.median(full_times))

        n_proposed = float(proposed_counts[0])
        n_theoretical = float(theoretical_counts[0])
        S1_val = float(selected_rows[0])
        S2_val = float(selected_columns[0])

        coefficient_savings = 100.0 * (1.0 - n_proposed / full_count)
        theoretical_savings = 100.0 * (1.0 - n_theoretical / full_count)
        speedup = t_full / t_proposed if t_proposed > 0 else np.nan

        proposed_MB, full_MB, storage_savings = storage_estimates(S1_val, S2_val)

        rows.append({
            "Function": name,
            "Full coefficient count": full_count,
            "Proposed actual coefficient count": n_proposed,
            "Proposed theoretical coefficient count": n_theoretical,
            "Coefficient savings (%)": coefficient_savings,
            "Theoretical savings (%)": theoretical_savings,
            "Selected rows S1": S1_val,
            "Selected columns S2": S2_val,
            "Full construction time (s)": t_full,
            "Proposed total time (s)": t_proposed,
            "Runtime speedup": speedup,
            "Full storage (MB)": full_MB,
            "Proposed storage (MB)": proposed_MB,
            "Storage savings (%)": storage_savings,
        })

        print(
            f"  {name}: "
            f"coeffs = {int(n_proposed)}/{full_count}, "
            f"savings = {coefficient_savings:.2f}%, "
            f"speedup = {speedup:.3f}x, "
            f"storage savings = {storage_savings:.2f}%"
        )

    df = pd.DataFrame(rows)
    save_dataframe(df, "Table_6_5_efficiency", OUTPUT_DIR, index=False)

    print("\nTable 6.5:")
    print(df.to_string(index=False))

    return df


if __name__ == "__main__":
    run_table_6_5()
