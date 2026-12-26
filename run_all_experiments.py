"""
Run every Section 6 table and figure sequentially.
"""

import importlib
import sys
import time
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent

# (module, callable, label)
TASKS = [
    ("table_6_1_block_size_sensitivity", "main", "Table 6.1"),
    ("table_6_2_pinv_sensitivity", "main", "Table 6.2"),
    ("table_6_3_validation_tolerance", "main", "Table 6.3"),
    ("table_6_4_method_comparison", "run_table_6_4", "Table 6.4"),
    ("table_6_5_efficiency", "run_table_6_5", "Table 6.5"),
    ("table_6_6_error_components", "run_table_6_6", "Table 6.6"),
    ("generate_figures_6_1_to_6_8", "main", "Figures 6.1–6.8"),
    ("generate_figures_6_7_N_sweep", "main", "Fig. 6.7 (N-sweep)"),
    ("generate_figures_6_7_Q_sweep", "main", "Fig. 6.7 (Q-sweep)"),
]


def main():
    sys.path.insert(0, str(OUTPUT_DIR))
    for mod_name, func_name, label in TASKS:
        print("\n" + "=" * 70)
        print(f"Running {label}  ({mod_name}.{func_name})")
        print("=" * 70)
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(mod_name)
            getattr(mod, func_name)()
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {label} failed: {exc}")
            raise
        print(f"{label} finished in {time.perf_counter() - t0:.2f} s")

    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()
