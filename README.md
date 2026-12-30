# Financial Models

[![tests](https://github.com/sujitdhanuka/Financial-Models/actions/workflows/tests.yml/badge.svg)](https://github.com/sujitdhanuka/Financial-Models/actions/workflows/tests.yml)

Three risk models in tested Python: **Merton/KMV default risk**, **Value at Risk with backtesting**, and **card-fraud detection**.

![VaR backtest](results/var_backtest.png)

## Paper

[Testing Three Financial Risk Models](paper/paper.pdf) covers the methods, results and limitations ([LaTeX source](paper/paper.tex)).

## Results

### Value at Risk: NIFTY 50, 2008 to 2025

One-day 95% VaR over 4,235 days, each estimated from the previous 250 days only.

| Method | Violations | Rate (target 5%) | Kupiec p | Independence p |
|---|---|---|---|---|
| Historical | 212 | 5.0% | 0.99 | 0.014 |
| Parametric | 200 | 4.7% | 0.40 | 0.002 |
| EWMA (RiskMetrics) | 226 | 5.3% | 0.32 | 0.565 |
| Monte Carlo | 206 | 4.9% | 0.68 | 0.001 |

All four methods get the *number* of bad days right. Only EWMA avoids *clustering* them: the others adapt too slowly when volatility jumps, so their losses arrive back to back.

**At 99%, all four methods fail.** Losses exceed VaR on 1.4% to 1.8% of days instead of 1% ([checks](results/paper_checks.json)).

**GARCH with fat tails narrows that gap but does not close it.** From 2011 to 2025, losses exceed its 99% VaR on 1.3% of days, the closest of any method tested. It passes the Kupiec test narrowly (p = 0.07), and fails with some other window lengths ([notebook](Notebook/GARCH_Value_at_Risk.ipynb)).

### Merton default risk

| Firm | As of | Asset volatility | Debt / assets | Distance to default | Default probability |
|---|---|---|---|---|---|
| Infosys | 2021-11-10 | 21.0% | 0.04 | 15.86 | 0.00% |
| BPCL | 2021-11-10 | 15.3% | 0.48 | 4.88 | 0.00% |
| Tata Motors | 2021-07-15 | 17.6% | 0.67 | 2.42 | 0.78% |
| Yes Bank | 2021-11-10 | 5.5% | 0.91 | 2.36 | 0.90% |

Probabilities are one-year and risk-neutral, so they rank firms rather than forecast default rates. Merton also suits banks poorly, because deposits are not ordinary debt.

Tata Motors comes close to Yes Bank because its group accounts include Jaguar Land Rover. Using the parent company alone would give 0.01%.

### Card fraud

Trained on the first 60% of transactions, threshold chosen on the next 20%, tested on the last 20% (56,746 transactions, 74 frauds).

| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| Logistic regression | 0.696 | 0.74 | 0.68 |
| XGBoost | 0.798 | 0.95 | 0.72 |

With only 74 test frauds, each one moves recall by 1.4 points.

## Run it

```sh
pip install -r requirements.txt
pytest
export PYTHONPATH=.
python scripts/run_merton.py
python scripts/run_var.py --csv data/nifty50.csv   # omit --csv to download fresh prices
python scripts/run_fraud.py               # needs data/creditcard.csv
```

Download `creditcard.csv` from the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`.

`python scripts/paper_checks.py` reproduces the extra checks in the paper.

## Layout

| Path | Contents |
|---|---|
| `finmodels/merton.py` | Joint solve for asset value and volatility |
| `finmodels/var.py` | Four VaR methods, Kupiec and Christoffersen tests |
| `finmodels/garch.py` | GARCH(1,1) with normal or Student-t shocks, and rolling VaR |
| `finmodels/fraud.py` | Time-ordered split and threshold selection |
| `Performance optimisation.ipynb` | Separate teaching notebook on Python performance |

## Notebooks

| Topic | Notebook | Contents |
|---|---|---|
| Merton model | [Merton_Model](Notebook/Merton_Model.ipynb) | Yes Bank, Infosys, Tata Motors and BPCL over time |
| | [Merton_model_2](Notebook/Merton_model_2.ipynb) | Shorter version with Yes Bank and Tata Motors |
| Value at Risk | [Value_at_Risk](Notebook/Value_at_Risk.ipynb) | Four VaR methods on the NIFTY 50, backtested at 95% and 99% |
| | [GARCH_Value_at_Risk](Notebook/GARCH_Value_at_Risk.ipynb) | Volatility clustering, fat tails and a backtest against the simpler methods. Outline follows an [RPubs article](https://rpubs.com/ionaskel/VaR_Garch_market_risk) by ionaskel |
| Bankruptcy | [Bankruptcy](Notebook/Bankruptcy.ipynb) | Altman Z-score and XGBoost on Polish companies |
| Card fraud | [credit-card-fraud-detection](Notebook/Credit%20Card%20Fraud/credit-card-fraud-detection.ipynb) | Exploration, outlier detection, random forest and XGBoost. Draws on public Kaggle tutorials |
| | [undersampling_random_forest](Notebook/Credit%20Card%20Fraud/undersampling_random_forest.ipynb) | Random forest on an undersampled training set |
| | [imbalanced_data_tensorflow_tutorial](Notebook/Credit%20Card%20Fraud/imbalanced_data_tensorflow_tutorial.ipynb) | **Not original work:** study copy of the [TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data), © 2019 The TensorFlow Authors, Apache 2.0 |
| Loan default | [Loan_default](Notebook/Loan_default.ipynb) | Predicts loan loss with a decision tree. No saved results |

`Value_at_Risk` and `GARCH_Value_at_Risk` use the code in `finmodels/`. The others are earlier exploratory work, and for Merton and card fraud `finmodels/` supersedes them.

- **Merton:** the notebooks apply one balance sheet to every past date, so older default probabilities are not reliable. They also use the original 2021 inputs, which had errors for all four firms and are now corrected in `data/merton_inputs.csv`. `Merton_model_2` also applies the Yes Bank share count to Infosys by mistake. Tata Motors prices, NIFTY 50 closes and India VIX history are in `data/`.
- **Bankruptcy:** the notebook downloads its data (about 20 MB) on first use. The tested version of this work, with SHAP explanations, is in [explainable-ai-credit-risk](https://github.com/sujitdhanuka/explainable-ai-credit-risk).
- **Card fraud:** the notebooks need `data/creditcard.csv` (see above). The first two also import a local plotting helper, `plot_pca`, that is not included, so those cells will not run. They split transactions at random rather than by time, so their scores are not comparable with the table above.
- **Loan default:** needs `train_v2.csv` from the [Loan Default Prediction](https://www.kaggle.com/c/loan-default-prediction) competition in `data/`.

## Limitations

- Merton inputs in `data/merton_inputs.csv` are group figures at 31 March 2021, with a source for each. The Infosys figures come from search summaries of its filings, not the documents themselves.
- Counting every liability as debt overstates risk for firms with large trade payables, provisions or deposits.
- Asset volatility comes from one year of equity returns, so it lags sudden changes.
- Monte Carlo VaR assumes normal returns and therefore tracks the parametric method.

## Related

[explainable-ai-credit-risk](https://github.com/sujitdhanuka/explainable-ai-credit-risk) · [portfolio-optimisation](https://github.com/sujitdhanuka/portfolio-optimisation)

For education and research. Not investment advice.
