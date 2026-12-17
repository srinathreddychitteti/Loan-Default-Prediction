# Loan Default Prediction

[![CI](https://github.com/srinathreddychitteti/Loan-Default-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/srinathreddychitteti/Loan-Default-Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Predicts whether a bank customer will default on a loan, using **logistic regression**, an **SVM** and **XGBoost** on a heavily imbalanced dataset (only 3.3% of customers default).

## Dataset

`Default_Fin.csv` (from Kaggle) has 10,000 customers with these columns:

| Column | Description |
|---|---|
| `Employed` | 1 if employed, 0 otherwise |
| `Bank Balance` | current bank balance |
| `Annual Salary` | yearly salary |
| `Defaulted?` | target: 1 if the customer defaulted |

## Approach

1. **Exploration:** class balance, and bank balance vs. salary coloured by default.
2. **Cleaning:** zero bank balances are replaced with the median, and the row index is dropped.
3. **Stratified train/test split (75/25)** *before* any resampling, so the test set reflects real-world class balance and has no leaked rows.
4. **Random oversampling** of defaulters in the training set only.
5. **Models:** logistic regression (with feature scaling), RBF-kernel SVM and XGBoost.
6. **Evaluation:** precision, recall and F1 for the defaulter class. Accuracy is misleading here, since always predicting "no default" scores 97%.

## Results

On the untouched test set (2,500 customers, 83 defaulters), defaulter class:

| Model | Precision | Recall | F1-score |
|---|---|---|---|
| Logistic regression | 0.18 | 0.87 | 0.29 |
| SVM (RBF) | 0.16 | 0.88 | 0.27 |
| **XGBoost** | **0.35** | 0.55 | **0.43** |

- **XGBoost** gives the best precision/recall balance.
- **Logistic regression and SVM** catch almost 9 in 10 defaulters, but with many more false alarms. That is a reasonable choice when a missed default costs far more than a manual review.

The trained XGBoost model is saved as `xgb_model.json`.

## Run it

```bash
git clone https://github.com/srinathreddychitteti/Loan-Default-Prediction.git
cd Loan-Default-Prediction
pip install -r requirements.txt
jupyter notebook "Loan Default Prediction.ipynb"
```

Load the saved model in your own code:

```python
from xgboost import XGBClassifier

model = XGBClassifier()
model.load_model("xgb_model.json")
model.predict([[1, 8754.36, 532339.56]])   # Employed, Bank Balance, Annual Salary
```

## Next steps

- Tune the decision threshold to the bank's relative cost of false alarms and missed defaults.
- Compare oversampling with class weights and SMOTE.
- Use stratified cross-validation instead of a single split.

## License

[MIT](LICENSE) © Srinath Reddy Chitteti
