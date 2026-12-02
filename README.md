# Higgs Signal Selection on Simulated ATLAS Data

A machine learning study comparing logistic regression and XGBoost for Higgs signal selection using the ATLAS HiggsML 2014 benchmark. The goal is to maximize Approximate Median Significance (AMS), rather than classification accuracy alone.

**Tools:** Python, NumPy, Pandas, scikit-learn, XGBoost, Matplotlib

## Results at a glance

| Metric | Result |
| --- | ---: |
| Best held-out test AMS | **3.6507** |
| AMS improvement over the best logistic regression variant | **75.52%** |
| AMS gain from threshold optimization alone (unweighted XGBoost) | **24.24%** |
| Best test ROC-AUC | **0.9112** |

Weighted XGBoost with a validation-optimized decision threshold achieved the highest AMS. Unweighted XGBoost achieved the highest ROC-AUC.

## Problem and dataset

The task is to distinguish simulated Higgs boson signal events from background processes in the ATLAS HiggsML benchmark. Each event has 30 physics features and an event weight representing its contribution to the expected physical yield.

The [official CERN Open Data dataset](https://opendata.cern.ch/record/328) contains 818,238 simulated events. This project preserves the benchmark's original partitions:

| Split | Events | Purpose |
| --- | ---: | --- |
| Training (`t`) | 250,000 | Fit models and preprocessing |
| Validation (`b`) | 100,000 | Select hyperparameters and optimize thresholds |
| Test (`v`) | 450,000 | Evaluate frozen models and thresholds |
| Unused (`u`) | 18,238 | Excluded |

Only `PRI_*` and `DER_*` physics features are used as model inputs. Event identifiers, labels, weights and split metadata are excluded from the feature matrix to prevent leakage. Missing-value indicators (`-999`) are converted to `NaN`.

## Methodology

1. Perform exploratory analysis of the training set, including feature distributions, missingness and event weights.
2. Train logistic regression with median imputation, missingness indicators and standardization. Fit all preprocessing on training data only.
3. Train XGBoost using CPU histogram-based trees and native missing-value handling.
4. Compare unweighted fitting with sample-weighted fitting. Training weights are normalized to have mean one, preserving relative event weights.
5. Select XGBoost hyperparameters and each model's optimal decision threshold using validation AMS only.
6. Evaluate all six predefined configurations on the held-out test set, without retuning thresholds on test data.

### Evaluation metric: Approximate Median Significance

The HiggsML challenge uses a regularized significance metric based on the weighted yields of selected events:

$$
\mathrm{AMS} = \sqrt{2\left[(s+b+b_r)\ln\left(1+\frac{s}{b+b_r}\right)-s\right]}
$$

where $s$ is the selected signal yield, $b$ is the selected background yield, and $b_r=10$ is the regularization constant. AMS evaluation uses the original `KaggleWeight` values for each split. ROC-AUC and F1 are unweighted classification metrics.

The threshold optimizer sorts validation scores and evaluates every distinct attainable event selection using cumulative weighted yields. This exact search takes $O(n\log n)$ time and handles tied scores together.

## Experimental results

Results from the completed benchmark run, rounded to six decimal places:

| ID | Model | Threshold type | Threshold | Validation AMS | Test AMS | Test ROC-AUC | Test F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| E01 | Logistic regression | Default | 0.500000 | 2.003719 | 2.026277 | 0.816507 | 0.598761 |
| E02 | Logistic regression | Optimized | 0.433859 | 2.049036 | 2.063871 | 0.816507 | 0.639925 |
| E03 | Weighted logistic regression | Optimized | 0.004931 | 2.090767 | 2.079988 | 0.792525 | 0.597098 |
| E04 | XGBoost | Default | 0.500000 | 2.861257 | 2.878529 | **0.911248** | **0.761080** |
| E05 | XGBoost | Optimized | 0.820370 | 3.489925 | 3.576181 | **0.911248** | 0.573805 |
| E06 | Weighted XGBoost | Optimized | 0.031902 | **3.604829** | **3.650733** | 0.890730 | 0.546092 |

### ROC curves — held-out test set

![ROC curves for logistic regression and XGBoost on the held-out test set](docs/figures/test_roc.png)

Unweighted XGBoost obtained a ROC-AUC of 0.911248, compared with 0.816507 for unweighted logistic regression. ROC-AUC measures discrimination across thresholds; it is not an accuracy percentage.

### AMS threshold optimization — validation set

![Validation AMS as a function of the decision threshold for all four fitted model variants](docs/figures/validation_ams.png)

Thresholds were selected on validation data and then applied unchanged to the test set. For unweighted XGBoost, changing the threshold from 0.5 to 0.820370 increased test AMS from 2.878529 to 3.576181 (+24.24%) without retraining the model.

### Interpretation

- The preferred weighted XGBoost and weighted logistic regression variants were selected by validation AMS. Their held-out test AMS values were 3.650733 and 2.079988, respectively: a **75.52% relative improvement**.
- Weighted fitting improved the optimized XGBoost test AMS by a further 2.08% compared with its unweighted counterpart.
- The highest-AMS configuration has a lower F1-score than default XGBoost. This illustrates why optimizing a generic classification metric does not necessarily optimize the physics objective.

| Selected test yield | Default XGBoost (E04) | Weighted, optimized XGBoost (E06) |
| --- | ---: | ---: |
| Signal | 481.593442 | 217.596322 |
| Background | 27,821.030315 | 3,470.773975 |

The best-AMS configuration accepts less signal but also reduces the weighted background yield by approximately 87.52%. These are weighted yields, not raw event counts.

## Repository structure

```text
higgs-signal-selection/
├── data/raw/                     # Local CERN dataset (not committed)
├── docs/figures/                 # Published experimental plots
│   ├── test_roc.png
│   └── validation_ams.png
├── notebooks/
│   └── 01_walkthrough.ipynb
├── src/
│   ├── data.py                   # Data loading and benchmark partitions
│   ├── models.py                 # Logistic regression and XGBoost
│   ├── metrics.py                # AMS and exact threshold search
│   ├── plots.py                  # EDA and evaluation plots
│   ├── experiment.py             # Training and evaluation pipeline
│   └── predict.py                # Saved-model inference
├── tests/                       # Data and metric unit tests
├── results/                     # Local experiment outputs (not committed)
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce the experiments

### 1. Environment setup

Use 64-bit Python 3.11–3.13. From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python` in place of the Windows Python executable.

If a pinned package cannot be downloaded, try the official package index with `--index-url https://pypi.org/simple --no-cache-dir`. Record any dependency version changes when reproducing the experiments. Seaborn is not required.

### 2. Download the dataset

Download the full `atlas-higgs-challenge-2014-v2.csv.gz` dataset from the [CERN Open Data Portal](https://opendata.cern.ch/record/328) and place it under `data/raw/`. Both compressed and extracted CSV formats are supported. The original Kaggle training-only file and the UCI HIGGS dataset are not substitutes for this benchmark.

### 3. Train and evaluate

```powershell
.\.venv\Scripts\python.exe -m src.experiment --data data/raw/atlas-higgs-challenge-2014-v2.csv.gz --output results/run --jobs 4
```

Training is CPU-only. The default configuration uses seed 42 and five randomly sampled XGBoost configurations plus a baseline for each weighting variant. Use an unused output directory for subsequent runs (for example, `results/reproduction`).

### 4. Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 5. Optional notebook

```powershell
.\.venv\Scripts\python.exe -m pip install jupyter ipykernel
.\.venv\Scripts\python.exe -m jupyter notebook
```

Open `notebooks/01_walkthrough.ipynb` using the virtual environment's kernel.

## Generated outputs

The experiment saves the following under the selected output directory:

| Output | Description |
| --- | --- |
| `metrics.csv` | Test metrics and weighted signal/background yields |
| `validation_trials.csv` | Hyperparameter search results |
| `selected_models.json` | Selected parameters and frozen thresholds |
| `run_metadata.json` | Dataset checksum, split sizes, random seed and package versions |
| `report.md` | Automatically generated experimental report |
| `models/` | Fitted logistic regression and XGBoost models |
| `figures/` | EDA, ROC, precision-recall, AMS curves, confusion matrices and feature importance |

The two plots displayed above are copies of the generated `figures/test_roc.png` and `figures/validation_ams.png` files. The full dataset, environment and training outputs remain local.

## Limitations

This is a simulated particle physics benchmark, not a new Higgs discovery or an official ATLAS analysis. AMS is a regularized benchmark proxy and does not account for all systematic uncertainties. No uncertainty intervals were estimated. The validation set is reused for hyperparameter and threshold selection, which may introduce optimism. Weighted model scores are not necessarily calibrated probabilities. Test results are descriptive and should not be used for further model tuning.

## References

- ATLAS Collaboration, [Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014](https://opendata.cern.ch/record/328), CERN Open Data Portal, DOI: `10.7483/OPENDATA.ATLAS.DFGK.DB9U`.
- [ATLAS HiggsML challenge overview](https://opendata.cern.ch/docs/atlas-higgs-machine-learning-challenge).
- [Original Kaggle Higgs Boson Machine Learning Challenge](https://www.kaggle.com/competitions/higgs-boson).
- [scikit-learn documentation](https://scikit-learn.org/stable/) and [XGBoost documentation](https://xgboost.readthedocs.io/).
