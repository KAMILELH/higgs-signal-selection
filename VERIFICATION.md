# Implementation verification

- Python 3.13.5 with pinned dependencies in `requirements.txt`.
- Five unit tests passed (AMS equation, weighted yields, tie-aware exact threshold search, invalid weights, data split and feature leakage checks).
- A synthetic fixture with 1,800 events passed the end-to-end pipeline: four fitted models, six experiment rows, generated plots, saved model manifest and report.
- Saved logistic regression and XGBoost models were reloaded and used to predict 1,800 synthetic events successfully.
- The notebook structure was validated. It has not been executed on the actual CERN dataset.
- No real benchmark results or trained CERN models are included. The random-search path also completed on synthetic data (one candidate per XGBoost variant); full-scale resource use and results have not yet been verified on the original data.
