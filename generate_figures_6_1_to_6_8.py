"""
Figure generation driver for Section 6 experiments (Fig. 6.1 – 6.8).

Each figure function writes one PNG (when ``SAVE_FIGURES = True``) and
one CSV of the underlying plotted data into the script's directory.

Note: ``figure_6_7`` here uses the fixed truncation order N = N_DEFAULT.
For N-sweep and Q-sweep variants, see the dedicated scripts
``generate_figures_6_7_N_sweep.py`` and ``generate_figures_6_7_Q_sweep.py``.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from proposed_blockwise_CUR import (
    FourierCoefficientOracle,
    proposed_blockwise_CUR,
    truncated_pseudoinverse,
)
from experiment_utils import (
    DEFAULT_B1,
    DEFAULT_EPS_VAL,
    DEFAULT_ETA_PINV,
    DEFAULT_KAPPA_MAX,
    DEFAULT_KMAX,
    DEFAULT_N1,
    DEFAULT_PINV_ATOL,
    DEFAULT_QUAD_ORDER,
    DEFAULT_REF_ORDER,
    DEFAULT_SIMPSON_POINTS,
    DEFAULT_VAL_ORDER,
    FUNCTIONS,
    SHORT_METHOD_ORDER,
    adaptive_cross_approximation,
    construct_full_matrix,
    extract_selected_sets,
    qr_pivoted_cur,
    reference_fourier_matrix,
    theoretical_coefficient_count,
    truncated_svd,
    validation_errors,
)


# ============================================================
# A. Common experimental parameters
# ============================================================

N_DEFAULT = DEFAULT_N1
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

BLOCK_SIZES = [1, 2, 3, 4]
ETA_VALUES = [1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]

TIME_REPEATS = 10
SAVE_FIGURES = True
OUTPUT_DIR = Path(__file__).resolve().parent


# ============================================================
# B. Helpers
# ============================================================

def run_proposed(
    oracle,
    function_name,
    N1,
    N2,
    b1=B_DEFAULT,
    b2=B_DEFAULT,
    eta=ETA_DEFAULT,
    eps=EPS_DEFAULT,
):
    return proposed_blockwise_CUR(
        function_name=function_name,
        N1=N1,
        N2=N2,
        b1=b1,
        b2=b2,
        quadrature_order=QUAD_ORDER,
        validation_order=VALIDATION_ORDER,
        eta_pinv=eta,
        pinv_atol=PINV_ATOL,
        eps_val=eps,
        kappa_max=KAPPA_MAX,
        Kmax=KMAX,
        verbose=False,
        oracle=oracle,
    )


def save_figure(fig, filename):
    if SAVE_FIGURES:
        fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_csv(df, filename):
    df.to_csv(OUTPUT_DIR / filename, index=False)


# ============================================================
# C. Figure 6.1: Fourier coefficient magnitude distributions
# ============================================================

def figure_6_1():
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    N = N_DEFAULT
    summary_rows = []

    for ax, name in zip(axes.flat, FUNCTIONS):
        oracle = FourierCoefficientOracle(name, QUAD_ORDER)
        A = construct_full_matrix(oracle, N, N)
        mags = np.abs(A)

        summary_rows.append({
            "Function": name,
            "N": N,
            "Max_Magnitude": float(np.max(mags)),
            "Min_Magnitude": float(np.min(mags)),
            "Frobenius_Norm": float(np.linalg.norm(A, "fro")),
            "Count_Above_1e-6": int(np.sum(mags > 1e-6)),
            "Count_Above_1e-12": int(np.sum(mags > 1e-12)),
        })

        image = ax.imshow(
            np.log10(mags + 1.0e-16),
            origin="lower",
            extent=[-N - 0.5, N + 0.5, -N - 0.5, N + 0.5],
            aspect="auto",
        )
        ax.set_title(f"({name})")
        ax.set_xlabel(r"$k_2$")
        ax.set_ylabel(r"$k_1$")
        fig.colorbar(
            image,
            ax=ax,
            label=r"$\log_{10}|\widehat f_{k_1,k_2}^{(Q)}|$",
        )

    save_csv(pd.DataFrame(summary_rows), "Fig_6_1_coefficient_distributions.csv")
    fig.tight_layout()
    save_figure(fig, "Fig_6_1_coefficient_distributions.png")


# ============================================================
# D. Figure 6.2: Relative L2 error versus block size
# ============================================================

def figure_6_2():
    fig, ax = plt.subplots(figsize=(8, 5))
    records = []

    for name in FUNCTIONS:
        errors = []
        for b in BLOCK_SIZES:
            oracle = FourierCoefficientOracle(name, QUAD_ORDER)
            info = run_proposed(
                oracle, name, N_DEFAULT, N_DEFAULT, b1=b, b2=b
            )
            Acur = np.asarray(info["Acur"])
            _, err_rel, _ = validation_errors(
                name, Acur, N_DEFAULT, N_DEFAULT, simpson_points=SIMPSON_POINTS
            )
            errors.append(err_rel)
            records.append({
                "Function": name,
                "Block_Size": b,
                "Relative_L2_error": err_rel,
            })

        ax.semilogy(BLOCK_SIZES, errors, marker="o", label=name)

    save_csv(pd.DataFrame(records), "Fig_6_2_error_vs_block_size.csv")

    ax.set_xticks(BLOCK_SIZES)
    ax.set_xlabel("Block size (b1 = b2)")
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "Fig_6_2_error_vs_block_size.png")


# ============================================================
# E. Figure 6.3: Relative L2 error versus eta_pinv
# ============================================================

def figure_6_3():
    fig, ax = plt.subplots(figsize=(8, 5))
    records = []

    for name in FUNCTIONS:
        oracle = FourierCoefficientOracle(name, QUAD_ORDER)
        info = run_proposed(
            oracle, name, N_DEFAULT, N_DEFAULT, eta=ETA_DEFAULT
        )
        C = info["C"]
        R = info["R"]
        G = info["G"]

        errors = []
        for eta in ETA_VALUES:
            G_pinv, rank, kappa, _ = truncated_pseudoinverse(G, eta, atol=0.0)
            Acur = np.linalg.multi_dot([C, G_pinv, R])
            _, err_rel, _ = validation_errors(
                name, Acur, N_DEFAULT, N_DEFAULT, simpson_points=SIMPSON_POINTS
            )
            errors.append(err_rel)
            records.append({
                "Function": name,
                "eta_pinv": eta,
                "Relative_L2_error": err_rel,
                "Numerical_rank": rank,
                "Retained_condition_number": kappa,
            })

        ax.loglog(ETA_VALUES, errors, marker="o", label=name)

    save_csv(pd.DataFrame(records), "Fig_6_3_error_vs_pinv_threshold.csv")

    ax.set_xlabel(r"Pseudoinverse threshold $\eta_{\rm pinv}$")
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "Fig_6_3_error_vs_pinv_threshold.png")


# ============================================================
# F. Figure 6.4: Five-method comparison
# ============================================================

def figure_6_4():
    records = []

    for name in FUNCTIONS:
        oracle = FourierCoefficientOracle(name, QUAD_ORDER)
        info = run_proposed(oracle, name, N_DEFAULT, N_DEFAULT)
        A = construct_full_matrix(oracle, N_DEFAULT, N_DEFAULT)

        Acur = np.asarray(info["Acur"])
        rank = max(1, int(info.get("numerical_rank", 1)))

        methods = {
            "Full Fourier": A,
            "Truncated SVD": truncated_svd(A, rank),
            "QR-CUR": qr_pivoted_cur(A, rank, rcond=1e-12),
            "ACA": adaptive_cross_approximation(A, rank, tol=1e-12),
            "Proposed CUR": Acur,
        }

        for method in SHORT_METHOD_ORDER:
            Aapprox = methods[method]
            _, err_rel, _ = validation_errors(
                name, Aapprox, N_DEFAULT, N_DEFAULT, simpson_points=SIMPSON_POINTS
            )
            records.append({
                "Function": name,
                "Method": method,
                "Rank": rank if method != "Full Fourier" else min(A.shape),
                "Relative_L2_error": err_rel,
            })

    df = pd.DataFrame(records)
    save_csv(df, "Fig_6_4_method_comparison.csv")

    pivot = df.pivot(
        index="Function",
        columns="Method",
        values="Relative_L2_error",
    ).reindex(columns=SHORT_METHOD_ORDER)

    ax = pivot.plot(kind="bar", figsize=(11, 6), logy=True, width=0.8)
    ax.set_ylabel(r"Relative $L^2$ error")
    ax.set_xlabel("Test function")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(title="Method")
    plt.tight_layout()
    save_figure(ax.figure, "Fig_6_4_five_method_comparison.png")


# ============================================================
# G. Figure 6.5: End-to-end computational time
# ============================================================

def _time_full_fourier(function_name, N, repeats):
    oracle = FourierCoefficientOracle(function_name, QUAD_ORDER, use_batch=False)
    _ = construct_full_matrix(oracle, N, N)

    times = []
    for _ in range(repeats):
        oracle = FourierCoefficientOracle(function_name, QUAD_ORDER, use_batch=False)
        t0 = time.perf_counter()
        _ = construct_full_matrix(oracle, N, N)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def _time_factorization_steps(function_name, N, rank, repeats):
    oracle = FourierCoefficientOracle(function_name, QUAD_ORDER)
    A = construct_full_matrix(oracle, N, N)

    _ = truncated_svd(A, rank)
    _ = qr_pivoted_cur(A, rank, rcond=1e-12)
    _ = adaptive_cross_approximation(A, rank, tol=1e-12)

    svd_times, qr_times, aca_times = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = truncated_svd(A, rank)
        svd_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = qr_pivoted_cur(A, rank, rcond=1e-12)
        qr_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = adaptive_cross_approximation(A, rank, tol=1e-12)
        aca_times.append(time.perf_counter() - t0)

    return (
        float(np.median(svd_times)),
        float(np.median(qr_times)),
        float(np.median(aca_times)),
    )


def _time_proposed(function_name, N, repeats):
    oracle = FourierCoefficientOracle(function_name, QUAD_ORDER, use_batch=False)
    last_info = run_proposed(oracle, function_name, N, N)

    times = []
    for _ in range(repeats):
        oracle = FourierCoefficientOracle(function_name, QUAD_ORDER, use_batch=False)
        t0 = time.perf_counter()
        last_info = run_proposed(oracle, function_name, N, N)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), last_info


def figure_6_5():
    records = []
    name = "f4"

    for N in N_VALUES:
        t_proposed, info = _time_proposed(name, N, TIME_REPEATS)
        rank = max(1, int(info.get("numerical_rank", 1)))

        t_full = _time_full_fourier(name, N, TIME_REPEATS)
        dt_svd, dt_qr, dt_aca = _time_factorization_steps(
            name, N, rank, TIME_REPEATS
        )

        records.append({
            "N": N,
            "Target rank": rank,
            "Full Fourier time": t_full,
            "Truncated SVD time": t_full + dt_svd,
            "QR-CUR time": t_full + dt_qr,
            "ACA time": t_full + dt_aca,
            "Proposed CUR time": t_proposed,
        })

    df = pd.DataFrame(records)
    save_csv(df, "Fig_6_5_computational_time.csv")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(df["N"], df["Full Fourier time"],
              marker="o", label="Full Fourier (build only)")
    ax.loglog(df["N"], df["Truncated SVD time"],
              marker="v", label="Truncated SVD (build + SVD)")
    ax.loglog(df["N"], df["QR-CUR time"],
              marker="s", label="QR-CUR (build + pivoted QR)")
    ax.loglog(df["N"], df["ACA time"],
              marker="^", label="ACA (build + ACA)")
    ax.loglog(df["N"], df["Proposed CUR time"],
              marker="D", label="Proposed CUR (end-to-end)")

    ax.set_xlabel(r"Fourier truncation order $N_1=N_2=N$")
    ax.set_ylabel("Median execution time (seconds)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="Method")
    fig.tight_layout()
    save_figure(fig, "Fig_6_5_time_vs_truncation_order.png")

    return df


# ============================================================
# H. Figure 6.6: Number of coefficient integrals versus N
# ============================================================

def figure_6_6():
    name = "f4"
    records = []

    for N in N_VALUES:
        oracle = FourierCoefficientOracle(name, QUAD_ORDER)
        info = run_proposed(oracle, name, N, N)

        T1, T2 = extract_selected_sets(info)
        S1, S2 = len(T1), len(T2)

        full_count = (2 * N + 1) ** 2
        theoretical = theoretical_coefficient_count(N, N, S1, S2)
        actual = oracle.number_of_integrals

        records.append({
            "N": N,
            "Full matrix": full_count,
            "Proposed theoretical": theoretical,
            "Proposed actual": actual,
            "S1": S1,
            "S2": S2,
        })

    df = pd.DataFrame(records)
    save_csv(df, "Fig_6_6_coefficient_integral_counts.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["N"], df["Full matrix"],
            marker="o", label="Full Fourier matrix")
    ax.plot(df["N"], df["Proposed theoretical"],
            marker="s", label="Proposed CUR: theoretical")
    ax.plot(df["N"], df["Proposed actual"],
            marker="^", linestyle="--",
            label="Proposed CUR: actual queries")

    ax.set_xlabel(r"Fourier truncation order $N_1=N_2=N$")
    ax.set_ylabel("Number of Fourier coefficient integrals")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "Fig_6_6_coefficient_integrals_vs_order.png")


# ============================================================
# I. Figure 6.7: fixed N error components (see N/Q-sweep scripts
#    for the sweep variants)
# ============================================================

def figure_6_7():
    records = []
    N = N_DEFAULT

    for name in FUNCTIONS:
        A_ref = reference_fourier_matrix(name, N, N, order=REFERENCE_ORDER)

        oracle = FourierCoefficientOracle(name, QUAD_ORDER)
        info = run_proposed(oracle, name, N, N)
        Acur_eta = np.asarray(info["Acur"])
        A_Q = construct_full_matrix(oracle, N, N)

        E_trunc_abs, _, _ = validation_errors(
            name, A_ref, N, N, simpson_points=SIMPSON_POINTS
        )
        E_quad = float(np.linalg.norm(A_ref - A_Q, "fro"))
        E_cur = float(np.linalg.norm(A_Q - Acur_eta, "fro"))

        records.append({
            "Function": name,
            "Fourier truncation": E_trunc_abs,
            "Quadrature": E_quad,
            "CUR": E_cur,
        })

    df = pd.DataFrame(records)
    save_csv(df, "Fig_6_7_error_components.csv")

    ax = df.set_index("Function").plot(
        kind="bar", figsize=(10, 6), logy=True, width=0.8
    )
    ax.set_ylabel(r"Absolute $L^2$ / Frobenius error magnitude")
    ax.set_xlabel("Test function")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(title="Error component")
    plt.tight_layout()
    save_figure(ax.figure, "Fig_6_7_error_components.png")


# ============================================================
# J. Figure 6.8: Numerical verification of error decomposition
# ============================================================

def figure_6_8():
    records = []
    N = N_DEFAULT

    for name in FUNCTIONS:
        A_ref = reference_fourier_matrix(name, N, N, order=REFERENCE_ORDER)

        oracle = FourierCoefficientOracle(name, QUAD_ORDER)
        info = run_proposed(oracle, name, N, N)
        Acur_eta = np.asarray(info["Acur"])
        A_Q = construct_full_matrix(oracle, N, N)

        E_quad = float(np.linalg.norm(A_ref - A_Q, "fro"))
        E_cur = float(np.linalg.norm(A_Q - Acur_eta, "fro"))
        E_total = float(np.linalg.norm(A_ref - Acur_eta, "fro"))
        E_bound = E_quad + E_cur

        records.append({
            "Function": name,
            "Quadrature error": E_quad,
            "CUR error": E_cur,
            "Sum of components": E_bound,
            "Direct total error": E_total,
        })

    df = pd.DataFrame(records)
    save_csv(df, "Fig_6_8_decomposition_verification.csv")

    x = np.arange(len(df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, df["Direct total error"],
           width, label="Direct total error")
    ax.bar(x + width / 2, df["Sum of components"],
           width, label="Sum of component errors")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Function"])
    ax.set_ylabel("Coefficient-matrix Frobenius error")
    ax.set_xlabel("Test function")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "Fig_6_8_error_decomposition_verification.png")


# ============================================================
# K. Main program
# ============================================================

def main():
    for fig_fn, label in [
        (figure_6_1, "Figure 6.1"),
        (figure_6_2, "Figure 6.2"),
        (figure_6_3, "Figure 6.3"),
        (figure_6_4, "Figure 6.4"),
        (figure_6_5, "Figure 6.5"),
        (figure_6_6, "Figure 6.6"),
        (figure_6_7, "Figure 6.7"),
        (figure_6_8, "Figure 6.8"),
    ]:
        fig_fn()
        print(f"{label} completed.")

    print(f"\nAll figures and CSV data files written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
