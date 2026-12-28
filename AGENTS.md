# AGENTS.md — Standing Project Rules

Paper: **"Leakage-Aware Temporal-Behavioural Modeling and Cost-Sensitive Decision Optimization for Financial Fraud Detection"** (IEEE ICDSBS 2027, Business Systems track, 4–5 pages, double-blind 2-column IEEE format).

## 1. Reproducibility
- Global random seed: `42` everywhere (`PYTHONHASHSEED=42`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, bootstrap resampling).
- Use `.venv\Scripts\python.exe` for all scripts and tests.
- All outputs (JSON metrics, CSV tables, Parquet splits, figures) must be regenerated cleanly by running scripts `01` through `06` sequentially.
- Zero fabricated or placeholder metrics. Every number in `paper/main.tex` must trace directly to `results/*.json`.

## 2. Strict Zero Data Leakage
- Chronological non-overlapping splits (`70% Train / 15% Validation / 15% Test`) by timestamp (`step` for PaySim, `TransactionDT` for IEEE-CIS). No timestamp may span across two splits.
- All rolling/expanding window features MUST use strictly past timestamps only:
  - DuckDB `RANGE BETWEEN <w> PRECEDING AND 1 PRECEDING` (excludes current row and all same-timestamp rows to avoid arbitrary file-order leakage).
  - Never use `isFraud` (past, current, or future) inside feature engineering.
- Strictly exclude from model inputs:
  - PaySim: `isFlaggedFraud`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `nameOrig`, `nameDest`, raw `step`. (Raw balance columns are permitted ONLY in the isolated Exp 6 leakage-sensitivity script logging to `results/leakage_sensitivity.json`.)
  - IEEE-CIS: `TransactionID`, `card1`, `card2`, raw `TransactionDT`, `isFraud`.
- Fit all imputers, scalers, categorical encoders, and feature selectors strictly on the 70% Train split.
- Fit probability calibrators and decision thresholds strictly on the 15% Validation split (never on Test).
- `pytest tests/test_no_leakage.py` MUST pass 100% before any model training runs.

## 3. Memory Optimization (15.7 GiB RAM host)
- Downcast numeric columns to `float32` / `int32` / `int8` / `uint8`.
- Use disk-backed DuckDB (`memory_limit='4GB'`, explicit `temp_directory`) for large CSV ingestion, joins, and window aggregations on PaySim (6.36M rows) and IEEE-CIS (590k × 434 cols).
- Free large intermediate arrays explicitly (`del`, `gc.collect()`).
- Prefer memory-safe tree/linear/batched-MLP configurations (e.g., `tree_method='hist'`, `force_col_wise=True`, bounded `max_samples` for Random Forest on PaySim, `partial_fit` mini-batching for MLP).

## 4. Double-Blind & Academic Prose Rules (`paper/main.tex`)
- Author block MUST be `\author{\IEEEauthorblockN{Anonymous Authors}}`.
- Do NOT include author names, institution names, emails, local paths, or personal URLs anywhere in `paper/main.tex` or figure labels.
- Use objective, crisp IEEE academic prose. Avoid buzzwords such as "delve", "testament", "pivotal", "groundbreaking", "revolutionary", "unprecedented", "tapestry", "underscore", "seamlessly".
- Report honest findings transparently, including cases where simpler baselines match or outperform gradient boosting or where calibration/cost policies show trade-offs.
- Cite only verified real publications with accurate metadata.
