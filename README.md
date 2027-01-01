# Credit Risk Intelligence: Cost-aware Classification and Calibration

## Problem statement
Credit review teams face asymmetric errors: missing a risky applicant and incorrectly flagging a lower-risk applicant have different costs. Can a historical benchmark support transparent comparison of classification models and operating thresholds?

## Why it matters
A model with strong discrimination can still misestimate probabilities or make costly decisions. Calibration, cost-sensitive thresholds and subgroup error analysis provide a richer assessment.

## Business / research questions
- Which model ranks higher-risk records most effectively?
- How does the assumed 5:1 missed-risk versus false-alarm cost change the threshold?
- Are errors distributed differently across age groups?

## Audience
Financial risk analysts and model governance teams.

## Dataset and attribution
Hofmann, Statlog (German Credit Data), UCI: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (historical 1,000-record benchmark; UCI metadata supplies cost matrix).

## Approach
Mixed-feature preprocessing, dummy/logistic/random forest comparison, calibrated out-of-fold training probabilities for threshold selection, final holdout discrimination and cost, subgroup audit and importance.

## Scope and limitations
Historical coding and labels may reflect outdated practices and bias. Protected/sensitive attributes (including combined personal status/sex, foreign-worker status and age) are excluded from model training; proxies remain. This is educational, not a lending system. Cost units are relative assumptions, not currency.

## Start here: read the executed notebook
Open **analysis.ipynb** directly on GitHub. It contains actual tables, plots, numbered code cells, step-by-step explanations and reference findings. The notebook is the primary workflow. The retained command-line pipeline reproduces the core analysis; the expanded notebook adds visualizations and diagnostics.

## Run locally
Python 3.10+ recommended. Run from this project directory.
```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```
Or upload `analysis.ipynb` to Google Colab and run all cells (CPU). Four UCI notebooks download their datasets automatically; you can also set PORTFOLIO_DATA_FILE to a local source file before loading. The diabetes dataset is bundled with scikit-learn. If download fails, obtain german.data from the official dataset page and pass --data PATH.

## Outputs
CSV audit and analytical tables, PNG visualizations, JSON evaluation metrics, and a serialized model when applicable. Review the notebook for method choices and evidence. Do not unpickle files from untrusted sources.

## Repository organization
- `analysis.ipynb`: narrative, executable workflow
- `run.py`: reproducible command-line pipeline
- `requirements.txt`: dependencies
- `tests/`: basic regression/validation tests
- `reference_results/`: outputs from an actual run against public data
- `.github/workflows/check.yml`: offline syntax/unit check

## Reference results
The calibrated **random_forest** model selected via training CV attained held-out ROC-AUC **0.796** and average precision 0.630. Training-only threshold selection yielded 0.18. On the holdout, assumed relative cost was 0.580 per record versus 0.896 at threshold 0.50. Recall rose to 85.3%, with a false-positive rate of 51.4%. This exposes the tradeoff: flagging more applicants may reduce assumed cost while imposing more reviews. Audit subgroup errors before drawing any fairness conclusion.

Reference outputs were generated from the real public dataset.

## Responsible use
This independent educational portfolio project is not a production or clinical/financial decision system. Dataset owners retain their respective rights. Cite the data source above.


## Notebook execution evidence
### Reference findings

The calibrated **random_forest** achieved test ROC-AUC **0.796**, average precision 0.630, and Brier loss 0.161. The training-selected threshold (0.18) produced relative test cost 0.580 per record versus 0.896 at 0.50. Recall increased to 85.3%, but the false-positive rate was 51.4%. This demonstrates a cost/coverage trade-off on a historical benchmark, not an operational lending recommendation.


The expanded notebook's outputs were captured from actual execution in Python. The included results are educational benchmark evidence, not products validated for deployment.
