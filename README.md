# Blockwise CUR Fourier Approximation

Deterministic simultaneous row/column frequency-block enrichment
(blockwise CUR) for bivariate periodic Fourier coefficient matrices,
together with a complete reproducibility package for the Section 6
experiments (Tables 6.1–6.6, Figures 6.1–6.8).


### File responsibilities at a glance

| File | Entry point | What it does |
|---|---|---|
| `proposed_blockwise_CUR.py` | `proposed_blockwise_CUR()` | Core algorithm; also exports `FourierCoefficientOracle`, `truncated_pseudoinverse`, `evaluate_fourier_matrix`, `test_function` |
| `experiment_utils.py` | — | Shared defaults, baselines (`truncated_svd`, `qr_pivoted_cur`, `adaptive_cross_approximation`), validation metrics (`validation_errors`), I/O (`save_dataframe`) |
| `generate_figures_6_1_to_6_8.py` | `main()` | Figures 6.1–6.8 with fixed defaults |
| `generate_figures_6_7_N_sweep.py` | `main()` | Figure 6.7 as a function of truncation order N |
| `generate_figures_6_7_Q_sweep.py` | `main()` | Figure 6.7 as a function of quadrature order Q |
| `table_6_1_block_size_sensitivity.py` | `main()` | Block sizes `(b1, b2) ∈ {(1,1), (2,2), (3,3), (4,4), (2,4)}` |
| `table_6_2_pinv_sensitivity.py` | `main()` | `η_pinv ∈ {1e-14, …, 1e-4}` |
| `table_6_3_validation_tolerance.py` | `main()` | `ε_val ∈ {1e-3, 1e-4, 1e-5, 1e-6}` |
| `table_6_4_method_comparison.py` | `run_table_6_4()` | Five methods on four functions |
| `table_6_5_efficiency.py` | `run_table_6_5()` | Timing, coefficient counts, storage savings |
| `table_6_6_error_components.py` | `run_table_6_6()` | Error decomposition: truncation / quadrature / CUR / pinv |
| `run_all_experiments.py` | `main()` | Sequentially runs all of the above |

---

### Requirements

- **Python** ≥ 3.9 (tested up to 3.12)
- **numpy** ≥ 1.24
- **scipy** ≥ 1.10
- **pandas** ≥ 2.0
- **matplotlib** ≥ 3.7
- **openpyxl** ≥ 3.1 (optional; enables `.xlsx` output)

Full contents in [Appendix A](#appendix-a-requirementstxt).

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/blockwise-cur-fourier.git
cd blockwise-cur-fourier

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify
python -c "import numpy, scipy, pandas, matplotlib; print('OK')"
