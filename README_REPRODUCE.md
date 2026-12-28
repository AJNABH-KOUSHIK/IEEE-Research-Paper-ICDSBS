# Reproducibility Package — Leakage-Aware Fraud Detection

## 1. Environment & Pinned Dependencies
- **OS / Hardware:** Windows (12 logical CPUs, 15.7 GiB RAM)
- **Python:** `3.12.7`
- **Install exact versions:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements_v2.txt
  ```

## 2. Raw Dataset Provenance (Not Redistributed)
Place the original Kaggle CSVs under `data/raw/` (subject to original Kaggle competition terms):
1. **PaySim:** `PS_20174392719_1491204439457_log.csv` (6,362,620 rows, 11 columns)
2. **IEEE-CIS:** `train_transaction.csv` (590,540 rows, 394 columns) + `train_identity.csv` (144,233 rows, 41 columns)

## 3. Execution Order
### Baseline Static Pipeline (V1)
```powershell
.venv\Scripts\python.exe src\01_data_audit.py
.venv\Scripts\python.exe src\02_feature_engineering.py --dataset all
.venv\Scripts\python.exe -m pytest tests\test_no_leakage.py -v
.venv\Scripts\python.exe src\03_train_baselines_and_models.py
.venv\Scripts\python.exe src\04_ablation_and_leakage_sensitivity.py
.venv\Scripts\python.exe src\05_calibration_and_cost_optimization.py
.venv\Scripts\python.exe src\06_generate_figures.py
```

### Rolling-Origin, Label-Delay & Capacity-Constrained Pipeline (V2)
```powershell
.venv\Scripts\python.exe -m pytest tests\test_v2_leakage.py -v
.venv\Scripts\python.exe src\v2_01_feature_audit.py
.venv\Scripts\python.exe src\v2_02_rolling_experiments.py
.venv\Scripts\python.exe src\v2_03_calibration_and_capacity.py
.venv\Scripts\python.exe src\v2_04_ablation_and_importance.py
.venv\Scripts\python.exe src\v2_05_figures_and_tables.py
```

## 4. Key Output Artifacts
- `results/v2/feature_audit_v2.json`: Collinearity audit, pruned features, and relational degree features.
- `results/v2/rolling_results.json`: Raw P3/P4/P5/P6 metrics across W1--W3, label delays, and seeds `42..46`.
- `results/v2/final_metrics_v2.json` & `summary_tables_v2.csv`: Calibration, daily block-bootstrap CIs (`B=1,000`), and capacity-K policy comparisons.
- `results/v2/importance_stability.json`: Permutation PR-AUC importance across rolling windows.
- `figures/v2/`: 300-DPI PNG/PDF figures (`fig_v2_architecture`, `fig_v2_rolling_delay`, `fig_v2_capacity`).
- `paper/main_v2.tex`: Double-blind IEEEtran manuscript.
