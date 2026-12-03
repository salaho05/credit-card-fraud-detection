# Credit Card Fraud Detection: Statistical Comparison of Classifiers

This project compares **LDA**, **RBF-kernel SVM** and **XGBoost** for detecting fraudulent card transactions. To check whether the differences between models are real, it applies the protocol of **Demšar (2006)**: a **Friedman** omnibus test, then **Nemenyi** post-hoc tests, both run on stratified 10-fold cross-validation.
*The notebook and the report are written in French.*

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB / Kaggle):

- 284,807 European card transactions, of which 492 are frauds (**0.17 %**, imbalance ratio 578:1)
- Features: V1–V28 (PCA-anonymised), `Amount` and `Time`

## Method

- **Imbalance**: random undersampling of legitimate transactions down to 30 % frauds (1,640 observations), plus class weighting (`class_weight='balanced'` for the SVM, `scale_pos_weight` for XGBoost)
- **Features**: log and standardised `Amount`, standardised `Time`
- **Pipelines**: `StandardScaler → classifier`; the scaler is refit on each training fold
- **Validation**: stratified 10-fold CV, with 5 metrics per fold (ROC-AUC, PR-AUC, F1, precision, recall)
- **Statistics**: Friedman test per metric; when it is significant, Nemenyi pairwise tests (`scikit-posthocs`)

## Results

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| LDA | 0.975 ± 0.014 | 0.964 ± 0.015 | 0.873 ± 0.037 | **0.988** ± 0.021 | 0.785 ± 0.060 |
| SVM (RBF) | 0.982 ± 0.013 | 0.971 ± 0.017 | 0.917 ± 0.031 | 0.947 ± 0.028 | 0.890 ± 0.055 |
| **XGBoost** | **0.983** ± 0.012 | **0.974** ± 0.015 | **0.931** ± 0.031 | 0.970 ± 0.025 | **0.896** ± 0.057 |

| Metric | Friedman χ² | p-value | Significant pairs (Nemenyi, α = 0.05) |
|---|---|---|---|
| ROC-AUC | 3.80 | 0.150 | none (Friedman not significant) |
| PR-AUC | 6.20 | 0.045 | LDA < XGBoost |
| F1 | 16.67 | 0.0002 | LDA < SVM, LDA < XGBoost |
| Precision | 10.59 | 0.005 | LDA > SVM |
| Recall | 17.20 | 0.0002 | LDA < SVM, LDA < XGBoost |

**Takeaways**

- XGBoost has the best average score on 4 of the 5 metrics, but it is **not statistically distinguishable from the SVM** (F1: p = 0.50; recall: p = 0.97).
- LDA is conservative: it has the highest precision but misses about 22 % of frauds, and it is significantly worse on F1 and recall.
- ROC-AUC fails to separate the three models. On this problem, F1, recall and PR-AUC are more informative.

<p align="center"><img src="figures/metrics_boxplots.png" width="85%"></p>
<p align="center"><img src="figures/nemenyi_pvalues.png" width="95%"></p>
<p align="center"><img src="figures/confusion_matrices.png" width="85%"></p>

## Repository structure

```
.
├── notebooks/fraud_detection.ipynb    # full pipeline, outputs included
├── figures/                           # exported figures
├── report/fraud_detection_report.pdf  # 17-page report (French)
├── requirements.txt
└── README.md
```

## Reproduce

Download `creditcard.csv` from Kaggle and put it next to the notebook, then run:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/fraud_detection.ipynb
```

## Limitations and next steps

- All scores are measured on the **undersampled** data (30 % fraud prevalence). On real traffic (0.17 % frauds), precision and PR-AUC would be much lower. The next step is to evaluate on an untouched hold-out set at the real prevalence.
- Undersampling and class weighting are used together, which pushes the models toward recall twice. Ablating one of them would clarify its effect.
- No hyperparameter tuning was done (nested CV would be the natural extension). Other avenues are cost-sensitive learning and SMOTE.

## Author

**Salaheddine Masmoudi**, INSEA
