# Fraud Detection

Simple end-to-end experiment for spotting fraudulent financial transactions. The work happens inside `Fraud-Detection.ipynb`, where we explore the data, engineer features, and train baseline models.

## Dataset
- Source file: `public/Data.csv` (≈6.3M rows, 11 columns such as `step`, `type`, `amount`, and `isFraud`).
- Original fields `nameOrig` and `nameDest` are dropped to avoid leaking identifiers into the model.
- `type` is one-hot encoded so the classifiers can consume it.

## Requirements
- Python 3.11+
- Core libraries used in the notebook: pandas, seaborn, matplotlib, scikit-learn, xgboost (installed in the included `venv` or via `pip install pandas seaborn matplotlib scikit-learn xgboost`).

## How to Run
1. (Optional) Create and activate a virtual environment.
2. Install dependencies: `pip install pandas seaborn matplotlib scikit-learn xgboost`.
3. Launch Jupyter: `jupyter notebook`.
4. Open `Fraud-Detection.ipynb`, run the cells in order.

## Notebook Flow
1. **Exploration** – preview rows, inspect dtypes, and summarize statistics.
2. **Visualization** – plot transaction type counts plus distributions for `isFraud` and `step`.
3. **Preprocessing** – one-hot encode `type`, remove ID columns, split the cleaned frame into train/test sets.
4. **Modeling** – fit classical classifiers (currently Logistic Regression) and print accuracy, R², recall, F1, and confusion matrix.

## Current Results
The balanced Logistic Regression baseline reaches perfect metrics on the sampled evaluation split:

- Accuracy / R² / Recall / F1: `1.0`
- Confusion matrix:
  ```
  [[16  0]
   [ 0  2]]
  ```

Use these numbers only as a sanity check—the sample used for demonstration is tiny (90 rows), so real-world performance must be revalidated on the full dataset.

