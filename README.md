# blockwise-cur-fourier
Package for deterministic blockwise CUR approximation of bivariate periodic Fourier coefficient matrices. Provides a cached Clenshaw-Curtis quadrature oracle and frequency-block enrichment algorithm. Reproduces Section 6 experiments (Tables 6.1–6.6, Figures 6.1–6.8), comparing with SVD, QR-CUR, and ACA baselines on four periodic test functions.

blockwise-cur-fourier/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── proposed_blockwise_CUR.py
├── experiment_utils.py
├── generate_figures_6_1_to_6_8.py
├── generate_figures_6_7_N_sweep.py
├── generate_figures_6_7_Q_sweep.py
├── table_6_1_block_size_sensitivity.py
├── table_6_2_pinv_sensitivity.py
├── table_6_3_validation_tolerance.py
├── table_6_4_method_comparison.py
├── table_6_5_efficiency.py
├── table_6_6_error_components.py
└── run_all_experiments.py
