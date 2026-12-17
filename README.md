# Credit Default Prediction with Sequence Models

Predicting which credit card customers will default, using American Express's monthly statement data. The project compares a simple payment rule, logistic regression, LightGBM, an MLP and a GRU that reads each customer's raw statement history, then blends the strongest models.

**Stack:** Python, pandas, scikit-learn, LightGBM, PyTorch (Apple MPS), pytest

## Results (validation set)

| Model | Input | AUC | AmEx metric | Defaults caught in riskiest 4% |
|---|---|---|---|---|
| P_2 rule (single feature, no training) | last payment ratio | 0.917 | 0.640 | 44.6% |
| Logistic regression | ~1,290 aggregate features | 0.959 | 0.783 | 64.8% |
| LightGBM | ~1,290 aggregate features | 0.962 | 0.794 | 66.4% |
| MLP (PyTorch) | ~1,290 aggregate features | 0.961 | 0.790 | 65.7% |
| GRU (PyTorch) | raw 13-month statement sequences | 0.961 | 0.792 | 66.2% |
| **Blend** (LightGBM 0.4, MLP 0.3, GRU 0.3) | rank average | **0.963** | **0.7975** | **67.0%** |

The **AmEx metric** is the competition's score, the average of a normalized Gini coefficient and the share of defaults captured in the riskiest 4% of customers. Non-defaulters count 20 times, because AmEx kept only 5% of them in the released data.

All numbers are on the validation split (about 68,800 customers). A test split of the same size is held out and has not been used for any decision.

## Key findings

1. **One feature carries most of the signal.** The latest payment ratio `P_2` alone reaches AUC 0.917. The trained models add their value mainly at the top of the risk ranking, where defaults captured in the riskiest 4% rise from 45% to 67%.
2. **History length is a risk signal.** Customers with all 13 statements default at 23%, while customers with shorter histories default at 32% to 46%.
3. **Missing values are informative.** In this dataset, integer columns encode missing values as −1. For several risk and delinquency features, a recorded value raises the default rate from about 24% to about 60%, so missingness flags were kept as features instead of being dropped or imputed.
4. **The GRU matched the GBDT but added little new information.** Reading the raw monthly sequences gave the same accuracy as LightGBM on engineered features (AUC 0.961 vs 0.962), but the two models' predictions were 0.98 rank-correlated. The engineered recency and trend features already captured most of the temporal signal, so blending improved the AmEx metric by only about 0.003.

<p>
<img src="reports/figures/default_rate_by_n_statements.png" width="48%">
<img src="reports/figures/gru_learning_curves.png" width="48%">
</p>

## Approach

**Data.** [AmEx Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction) on Kaggle: 5.5M monthly statements for 458,913 customers, 190 anonymized features grouped as delinquency, spend, payment, balance and risk. This project uses the compressed integer-dtype parquet version of the data.

**Split.** Customers (not statements) are split 70/15/15 into train, validation and test, stratified on the default label, so no customer's history appears in two splits.

**Features (tabular models).** For each numeric feature, per customer: last value, mean, standard deviation, min, max, last minus first, and last minus mean. Categorical features: last value and number of distinct values. Missingness flags for features more than 50% missing. Number of statements.

**Sequences (GRU).** Each customer becomes a right-padded matrix of up to 13 monthly statements (standardized features plus missing flags), with embeddings for categorical features. Arrays are built in two streaming passes over the raw file and stored on disk as memory-mapped float16, so the pipeline runs on a laptop with 8 GB of RAM. The GRU reads the hidden state at the last real statement plus a masked mean over all real statements.

**Leakage control.** Every statistic learned across customers (imputation values, scaling, category lists, duplicate-column detection) is fit on training customers only and saved for reuse.

## Repository structure

```
├── notebooks/
│   ├── 01_eda.ipynb              # data structure, missingness, single-feature signal
│   ├── 02_baselines.ipynb        # P_2 rule, logistic regression, LightGBM
│   ├── 03_mlp.ipynb              # MLP on aggregate features, blend with LightGBM
│   ├── 04_gru.ipynb              # GRU on raw sequences, 3-model blend
│   └── 05_test_evaluation.ipynb  # final test-set evaluation (not yet run)
├── src/creditseq/
│   ├── data.py                   # loading and customer-level split
│   ├── features.py               # customer-level aggregate features
│   ├── preprocessing.py          # fit/transform preprocessor for LR and MLP
│   ├── sequences.py              # streaming sequence builder and dataset
│   ├── train.py                  # generic PyTorch training loop
│   ├── evaluate.py               # AUC, Gini, AmEx metric, bootstrap CIs
│   └── models/                   # MLP and GRU
├── tests/                        # pytest unit tests
└── reports/figures/              # plots used in this README
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# data: accept the competition rules on Kaggle, then download into data/
#   - train.parquet from the "AMEX data - integer dtypes - parquet format" dataset
#   - train_labels.csv from the competition
# merge labels into data/train_labeled.parquet (see notebooks/01_eda.ipynb)

python src/creditseq/data.py        # customer-level split -> data/splits.parquet
python src/creditseq/features.py    # aggregate features -> data/features.parquet
pytest -q                           # unit tests
```
Then run the notebooks in order.

## Next steps

- Score the held-out test set once, with paired bootstrap confidence intervals for model differences
- Calibrate the blended score into a probability of default, correcting for the 5% subsampling of non-defaulters
- Choose an approval threshold from a profit curve
- Generate per-customer reason codes with SHAP
