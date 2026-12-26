from functools import lru_cache
import warnings
import numpy as np


# ============================================================
# 1. Test functions
# ============================================================

def test_function(name, x1, x2):
    """Evaluate one of the four bivariate periodic test functions."""

    if name == "f1":
        return np.exp(np.cos(x1) + np.cos(x2))

    elif name == "f2":
        return (
            np.sin(5.0 * x1 + 3.0 * x2)
            + np.cos(7.0 * x1 - 4.0 * x2)
        )

    elif name == "f3":
        return np.exp(np.cos(x1 + x2))

    elif name == "f4":
        return 1.0 / (3.0 + np.sin(x1) + np.cos(x2))

    else:
        raise ValueError(f"Unknown test function: {name!r}.")


# ============================================================
# 2. Clenshaw-Curtis quadrature on [-pi, pi]
# ============================================================

@lru_cache(maxsize=32)
def _clenshaw_curtis_cached(n):
    N = n - 1
    theta = np.pi * np.arange(n) / N
    x = np.cos(theta)

    w = np.zeros(n)

    if N % 2 == 0:
        w[0] = 1.0 / (N**2 - 1.0)
        w[-1] = w[0]

        v = np.ones(N - 1)
        for k in range(1, N // 2):
            v -= (
                2.0 * np.cos(2.0 * k * theta[1:N])
                / (4.0 * k**2 - 1.0)
            )
        v -= np.cos(N * theta[1:N]) / (N**2 - 1.0)
    else:
        w[0] = 1.0 / N**2
        w[-1] = w[0]

        v = np.ones(N - 1)
        for k in range(1, (N + 1) // 2):
            v -= (
                2.0 * np.cos(2.0 * k * theta[1:N])
                / (4.0 * k**2 - 1.0)
            )

    w[1:N] = 2.0 * v / N

    x = np.pi * x
    w = np.pi * w
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def clenshaw_curtis(n):
    """
    Clenshaw-Curtis quadrature with n nodes on [-pi, pi].

    n must be >= 2.
    """
    if n < 2:
        raise ValueError("At least two quadrature nodes are required.")

    x, w = _clenshaw_curtis_cached(int(n))
    return x.copy(), w.copy()


# ============================================================
# 3. Cached Fourier coefficient evaluator (separable + batched)
# ============================================================

class FourierCoefficientOracle:
    """
    Cached quadrature evaluator for bivariate Fourier coefficients:

        f_hat(k1, k2) = 1/(2*pi)^2 int_{-pi}^{pi} int_{-pi}^{pi}
                        f(x1, x2) exp(-i (k1*x1 + k2*x2)) dx1 dx2.

    Exploits the separability exp(-i(k1*x1 + k2*x2)) = exp(-i*k1*x1) * exp(-i*k2*x2)
    and caches both 1D phase vectors and evaluated (k1, k2) coefficients.
    """

    def __init__(self, function_name, quadrature_order=256, use_batch=True):
        self.function_name = function_name
        self.quadrature_order = int(quadrature_order)
        self.use_batch = bool(use_batch)

        self.x, self.w = clenshaw_curtis(self.quadrature_order)
        self.X1, self.X2 = np.meshgrid(self.x, self.x, indexing="ij")
        self.W = np.outer(self.w, self.w)
        self.F = test_function(function_name, self.X1, self.X2)

        self._WF = (self.W * self.F) / (2.0 * np.pi) ** 2

        self._exp_cache = {}
        self.cache = {}

    def _exp_1d(self, k):
        k_int = int(k)
        vec = self._exp_cache.get(k_int)
        if vec is None:
            vec = np.exp(-1j * k_int * self.x)
            self._exp_cache[k_int] = vec
        return vec

    def _exp_matrix(self, frequencies):
        return np.vstack([self._exp_1d(k) for k in frequencies])

    def coefficient(self, k1, k2):
        key = (int(k1), int(k2))
        val = self.cache.get(key)
        if val is None:
            e1 = self._exp_1d(key[0])
            e2 = self._exp_1d(key[1])
            val = complex(np.dot(e1, self._WF @ e2))
            self.cache[key] = val
        return val

    def coefficients_block(self, k1_values, k2_values):
        k1_list = [int(k) for k in k1_values]
        k2_list = [int(k) for k in k2_values]

        m = len(k1_list)
        n = len(k2_list)
        if m == 0 or n == 0:
            return np.empty((m, n), dtype=complex)

        missing_any = any(
            (k1, k2) not in self.cache
            for k1 in k1_list
            for k2 in k2_list
        )
        if not missing_any:
            out = np.empty((m, n), dtype=complex)
            for i, k1 in enumerate(k1_list):
                for j, k2 in enumerate(k2_list):
                    out[i, j] = self.cache[(k1, k2)]
            return out

        E1 = self._exp_matrix(k1_list)
        E2 = self._exp_matrix(k2_list)

        if m <= n:
            block = (E1 @ self._WF) @ E2.T
        else:
            block = E1 @ (self._WF @ E2.T)

        for i, k1 in enumerate(k1_list):
            for j, k2 in enumerate(k2_list):
                key = (k1, k2)
                if key not in self.cache:
                    self.cache[key] = complex(block[i, j])
                else:
                    block[i, j] = self.cache[key]

        return block

    @property
    def number_of_integrals(self):
        return len(self.cache)


# ============================================================
# 4. Symmetric frequency ordering
# ============================================================

def initial_frequency_set(b, N):
    if N < 0:
        raise ValueError("N must be non-negative.")
    return [0]


def new_frequency_block(k, b, N):
    if k < 1:
        raise ValueError("Block index k must be >= 1.")

    block = []
    for j in range((k - 1) * b + 1, k * b + 1):
        if j <= N:
            block.extend([-j, j])

    return block


def frequency_indices(frequencies, N):
    indices = np.array([int(k + N) for k in frequencies], dtype=int)

    if indices.size and (indices.min() < 0 or indices.max() > 2 * N):
        raise ValueError(
            "Frequency outside the admissible range [-N, N]."
        )

    return indices


# ============================================================
# 5. Construct C and R using cached coefficients (incremental)
# ============================================================

class CrossBuilder:
    def __init__(self, oracle, N1, N2):
        self.oracle = oracle
        self.N1 = int(N1)
        self.N2 = int(N2)

        self.frequencies1 = np.arange(-self.N1, self.N1 + 1, dtype=int)
        self.frequencies2 = np.arange(-self.N2, self.N2 + 1, dtype=int)

        self.C = np.empty((2 * self.N1 + 1, 0), dtype=complex)
        self.R = np.empty((0, 2 * self.N2 + 1), dtype=complex)

        self._cached_T1 = []
        self._cached_T2 = []
        self._row_map = {}
        self._col_map = {}

    def _eval_block(self, k1_list, k2_list):
        if hasattr(self.oracle, "coefficients_block") and getattr(
            self.oracle, "use_batch", True
        ):
            return self.oracle.coefficients_block(k1_list, k2_list)
        out = np.empty((len(k1_list), len(k2_list)), dtype=complex)
        for i, k1 in enumerate(k1_list):
            for j, k2 in enumerate(k2_list):
                out[i, j] = self.oracle.coefficient(k1, k2)
        return out

    def update(self, T1, T2):
        T1_ints = [int(k) for k in T1]
        T2_ints = [int(k) for k in T2]

        new_T2 = []
        seen_new_T2 = set()
        for k2 in T2_ints:
            if k2 not in self._col_map and k2 not in seen_new_T2:
                new_T2.append(k2)
                seen_new_T2.add(k2)

        if new_T2:
            new_cols = self._eval_block(self.frequencies1, new_T2)
            base_idx = len(self._cached_T2)
            self.C = (
                np.column_stack([self.C, new_cols])
                if self.C.shape[1] > 0
                else new_cols
            )
            for offset, k2 in enumerate(new_T2):
                self._col_map[k2] = base_idx + offset
            self._cached_T2.extend(new_T2)

        new_T1 = []
        seen_new_T1 = set()
        for k1 in T1_ints:
            if k1 not in self._row_map and k1 not in seen_new_T1:
                new_T1.append(k1)
                seen_new_T1.add(k1)

        if new_T1:
            new_rows = self._eval_block(new_T1, self.frequencies2)
            base_idx = len(self._cached_T1)
            self.R = (
                np.vstack([self.R, new_rows])
                if self.R.shape[0] > 0
                else new_rows
            )
            for offset, k1 in enumerate(new_T1):
                self._row_map[k1] = base_idx + offset
            self._cached_T1.extend(new_T1)

        if T2_ints == self._cached_T2:
            C_ordered = self.C
        else:
            col_order = [self._col_map[k2] for k2 in T2_ints]
            C_ordered = self.C[:, col_order]

        if T1_ints == self._cached_T1:
            R_ordered = self.R
        else:
            row_order = [self._row_map[k1] for k1 in T1_ints]
            R_ordered = self.R[row_order, :]

        return C_ordered, R_ordered


def construct_cross(oracle, N1, N2, T1, T2, builder=None):
    if builder is None:
        builder = CrossBuilder(oracle, N1, N2)

    return builder.update(T1, T2)


# ============================================================
# 6. Truncated Moore-Penrose pseudoinverse
# ============================================================

def truncated_pseudoinverse(G, eta_pinv, atol=1e-12):
    m, n = G.shape
    U, s, Vh = np.linalg.svd(G, full_matrices=False)

    if len(s) == 0 or s[0] == 0.0:
        return np.zeros((n, m), dtype=G.dtype), 0, np.inf, s

    threshold = max(eta_pinv * s[0], atol)
    retained = s >= threshold
    rank = int(np.sum(retained))

    if rank == 0:
        return np.zeros((n, m), dtype=G.dtype), 0, np.inf, s

    U_r = U[:, retained]
    Vh_r = Vh[retained, :]
    s_r = s[retained]

    G_pinv = (Vh_r.conj().T / s_r) @ U_r.conj().T
    kappa_ret = float(s[0] / s_r[-1])

    return G_pinv, rank, kappa_ret, s


# ============================================================
# 7. Evaluate the CUR Fourier approximation
# ============================================================

def evaluate_fourier_matrix(A, N1, N2, x1, x2):
    k1 = np.arange(-N1, N1 + 1)
    k2 = np.arange(-N2, N2 + 1)

    V1 = np.exp(1j * np.outer(np.asarray(x1), k1))
    V2 = np.exp(1j * np.outer(np.asarray(x2), k2))

    return V1 @ A @ V2.T


# ============================================================
# 8. Independent validation residual (precomputed & matrix-free)
# ============================================================

class _ValidationContext:
    def __init__(
        self,
        function_name,
        N1,
        N2,
        validation_order=101,
        delta_abs=1e-14,
    ):
        x, w = clenshaw_curtis(validation_order)
        X1, X2 = np.meshgrid(x, x, indexing="ij")

        self.F = test_function(function_name, X1, X2)
        self.W_norm = np.outer(w, w) / (2.0 * np.pi) ** 2

        function_squared = float(np.sum(self.W_norm * np.abs(self.F) ** 2))
        self.denom = max(np.sqrt(max(function_squared, 0.0)), delta_abs)

        k1 = np.arange(-N1, N1 + 1)
        k2 = np.arange(-N2, N2 + 1)
        self.V1 = np.exp(1j * np.outer(x, k1))
        self.V2_T = np.exp(1j * np.outer(x, k2)).T

    def residual_from_factors(self, C, G_pinv, R):
        V1C = self.V1 @ C
        RV2T = R @ self.V2_T

        if V1C.shape[1] <= RV2T.shape[0]:
            F_approx = V1C @ (G_pinv @ RV2T)
        else:
            F_approx = (V1C @ G_pinv) @ RV2T

        error_squared = float(
            np.sum(self.W_norm * np.abs(self.F - F_approx) ** 2)
        )
        return float(np.sqrt(max(error_squared, 0.0)) / self.denom)


def validation_residual(
    function_name,
    Acur,
    N1,
    N2,
    validation_order=101,
    delta_abs=1e-14,
):
    x, w = clenshaw_curtis(validation_order)
    X1, X2 = np.meshgrid(x, x, indexing="ij")

    F = test_function(function_name, X1, X2)
    F_approx = evaluate_fourier_matrix(Acur, N1, N2, x, x)

    W_norm = np.outer(w, w) / (2.0 * np.pi) ** 2

    error_squared = float(np.sum(W_norm * np.abs(F - F_approx) ** 2))
    function_squared = float(np.sum(W_norm * np.abs(F) ** 2))

    error_norm = np.sqrt(max(error_squared, 0.0))
    function_norm = np.sqrt(max(function_squared, 0.0))

    return float(error_norm / max(function_norm, delta_abs))


# ============================================================
# 9. Proposed simultaneous row-column enrichment algorithm
# ============================================================

def proposed_blockwise_CUR(
    function_name,
    N1=12,
    N2=12,
    b1=2,
    b2=2,
    quadrature_order=256,
    validation_order=101,
    eta_pinv=1e-10,
    pinv_atol=1e-12,
    eps_val=1e-5,
    kappa_max=1e10,
    Kmax=100,
    verbose=True,
    oracle=None,
    materialize_Acur=True,
):
    if N1 < 0 or N2 < 0:
        raise ValueError("N1 and N2 must be non-negative.")

    if b1 < 1 or b2 < 1:
        raise ValueError("Block sizes must be positive.")

    if (N1 > 0 and b1 > N1) or (N2 > 0 and b2 > N2):
        raise ValueError("Block sizes cannot exceed N1 or N2.")

    if oracle is None:
        oracle = FourierCoefficientOracle(function_name, quadrature_order)
    else:
        if not hasattr(oracle, "function_name"):
            raise ValueError(
                "Supplied oracle must expose a 'function_name' attribute."
            )
        if oracle.function_name != function_name:
            raise ValueError(
                "Supplied oracle was built for a different function."
            )
        if (
            hasattr(oracle, "quadrature_order")
            and quadrature_order is not None
            and oracle.quadrature_order != quadrature_order
        ):
            warnings.warn(
                f"Supplied oracle has quadrature_order={oracle.quadrature_order}, "
                f"which differs from quadrature_order={quadrature_order}. "
                "Using the supplied oracle as-is.",
                UserWarning,
                stacklevel=2,
            )

    effective_eta = eta_pinv
    if np.isfinite(kappa_max) and kappa_max > 0:
        min_eta_for_kappa = 1.0 / kappa_max
        if effective_eta < min_eta_for_kappa:
            warnings.warn(
                f"eta_pinv={eta_pinv:.2e} < 1/kappa_max={min_eta_for_kappa:.2e}; "
                "clamping effective truncation threshold to 1/kappa_max to "
                "prevent condition-number stagnation during enrichment.",
                UserWarning,
                stacklevel=2,
            )
            effective_eta = min_eta_for_kappa

    T1 = initial_frequency_set(b1, N1)
    T2 = initial_frequency_set(b2, N2)

    builder = CrossBuilder(oracle, N1, N2)
    val_ctx = _ValidationContext(
        function_name=function_name,
        N1=N1,
        N2=N2,
        validation_order=validation_order,
    )

    history = []
    final_result = None
    kappa_limit = kappa_max * (1.0 + 1e-12) if np.isfinite(kappa_max) else np.inf

    for k in range(Kmax + 1):
        C, R = construct_cross(oracle, N1, N2, T1, T2, builder=builder)

        I1 = frequency_indices(T1, N1)
        I2 = frequency_indices(T2, N2)

        G_from_C = C[I1, :]
        G_from_R = R[:, I2]

        if not np.allclose(G_from_C, G_from_R, rtol=1e-10, atol=1e-12):
            raise RuntimeError("Inconsistent core matrix.")

        G = G_from_C

        G_pinv, rnum, kappa_ret, singular_values = truncated_pseudoinverse(
            G, effective_eta, atol=pinv_atol
        )

        if rnum > 0:
            rho_val = val_ctx.residual_from_factors(C, G_pinv, R)
        else:
            rho_val = np.inf

        record = {
            "iteration": k,
            "number_rows": len(T1),
            "number_columns": len(T2),
            "numerical_rank": rnum,
            "retained_condition": kappa_ret,
            "validation_residual": rho_val,
            "coefficient_integrals": oracle.number_of_integrals,
            "singular_values": singular_values.copy(),
        }
        history.append(record)

        if verbose:
            resid_str = f"{rho_val:.4e}" if np.isfinite(rho_val) else "N/A"
            kappa_str = f"{kappa_ret:.4e}" if np.isfinite(kappa_ret) else "N/A"
            print(
                f"Iteration {k:2d}: "
                f"|T1|={len(T1):3d}, "
                f"|T2|={len(T2):3d}, "
                f"rank={rnum:3d}, "
                f"residual={resid_str}, "
                f"kappa={kappa_str}, "
                f"integrals={oracle.number_of_integrals}"
            )

        final_result = {
            "C": C,
            "R": R,
            "G": G,
            "G_pinv": G_pinv,
            "T1": list(T1),
            "T2": list(T2),
            "numerical_rank": rnum,
            "validation_residual": rho_val,
            "iterations": k,
            "retained_condition_number": kappa_ret,
            "rank": rnum,
            "rho_val": rho_val,
            "iteration": k,
            "kappa_ret": kappa_ret,
            "singular_values": singular_values,
        }

        if rnum >= 1 and rho_val <= eps_val and kappa_ret <= kappa_limit:
            if verbose:
                print("\nStopping criterion satisfied.")
            break

        if len(T1) == 2 * N1 + 1 and len(T2) == 2 * N2 + 1:
            if verbose:
                print("\nAll admissible frequencies have been selected.")
            break

        if k == Kmax:
            if verbose:
                print("\nMaximum iteration number reached.")
            break

        delta_T1 = new_frequency_block(k + 1, b1, N1)
        delta_T2 = new_frequency_block(k + 1, b2, N2)

        t1_set = set(T1)
        t2_set = set(T2)
        T1 = T1 + [q for q in delta_T1 if q not in t1_set]
        T2 = T2 + [q for q in delta_T2 if q not in t2_set]

    if materialize_Acur:
        final_result["Acur"] = np.linalg.multi_dot(
            [final_result["C"], final_result["G_pinv"], final_result["R"]]
        )
    else:
        final_result["Acur"] = None

    full_count = (2 * N1 + 1) * (2 * N2 + 1)
    integral_count = oracle.number_of_integrals

    converged = (
        final_result["numerical_rank"] >= 1
        and final_result["validation_residual"] <= eps_val
        and final_result["retained_condition_number"] <= kappa_limit
    )

    info = {
        "function": function_name,
        "N1": N1,
        "N2": N2,
        "block_sizes": (b1, b2),
        "iteration": final_result["iterations"],
        "number_rows": len(final_result["T1"]),
        "number_columns": len(final_result["T2"]),
        "numerical_rank": final_result["numerical_rank"],
        "retained_condition": final_result["retained_condition_number"],
        "validation_residual": final_result["validation_residual"],
        "coefficient_integrals": integral_count,
        "full_coefficient_count": full_count,
        "integral_saving_percent": 100.0 * (1.0 - integral_count / full_count),
        "history": history,
        "converged": converged,
    }

    final_result["info"] = info
    final_result["converged"] = converged

    return final_result


# ============================================================
# 10. Main experiment
# ============================================================

if __name__ == "__main__":
    functions = ["f1", "f2", "f3", "f4"]
    results = {}

    for name in functions:
        print("\n" + "=" * 70)
        print(f"Proposed blockwise CUR: {name}")
        print("=" * 70)

        result = proposed_blockwise_CUR(
            function_name=name,
            N1=32,
            N2=32,
            b1=2,
            b2=2,
            quadrature_order=256,
            validation_order=101,
            eta_pinv=1e-10,
            pinv_atol=1e-12,
            eps_val=1e-5,
            kappa_max=1e10,
            Kmax=32,
            verbose=True,
        )

        results[name] = result
        info = result["info"]

        print("\nFinal results")
        print("-" * 50)
        print("Function:", name)
        print("Iterations:", info["iteration"])
        print("Selected rows:", info["number_rows"])
        print("Selected columns:", info["number_columns"])
        print("Numerical rank:", info["numerical_rank"])
        print("Validation residual:", info["validation_residual"])
        print("Coefficient integrals:", info["coefficient_integrals"])
        print("Full coefficient count:", info["full_coefficient_count"])
        print("Integral savings (%):", info["integral_saving_percent"])
        print("Converged:", info["converged"])
