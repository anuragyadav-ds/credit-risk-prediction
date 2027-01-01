# Credit Risk Intelligence: Cost-Aware Classification and Calibration

## Project Overview

An end-to-end machine learning project focused on credit risk classification, probability calibration and cost-sensitive decision-making using historical financial data.

This project combines exploratory data analysis, statistical evaluation, machine learning, model interpretability and subgroup analysis to address a real-world financial risk management problem.

## Problem Statement

Financial institutions face significant challenges when evaluating the creditworthiness of applicants. Failing to identify a high-risk applicant and incorrectly flagging a lower-risk applicant can have different financial and operational consequences.

Can machine learning improve credit risk classification while accounting for asymmetric decision costs and probability calibration?

## Why It Matters

Data-driven credit risk modelling can potentially support:

- Financial risk assessment
- Creditworthiness evaluation research
- Cost-sensitive decision-making
- Risk management and model governance
- Probability-based risk classification
- Responsible and transparent machine learning

A model with strong predictive performance may still produce poorly calibrated probabilities or costly classification decisions. Therefore, this project evaluates both predictive performance and decision-making trade-offs.

## Business and Research Questions

- Which machine learning model identifies higher-risk applicants most effectively?
- How does probability calibration support risk assessment?
- How does a 5:1 missed-risk versus false-alarm cost ratio influence the classification threshold?
- Can cost-sensitive threshold optimization reduce assumed decision costs?
- Which applicant characteristics contribute most to model predictions?
- Are classification errors distributed differently across age groups?

## Dataset

**Source:** UCI Machine Learning Repository — Statlog (German Credit Data).

**Author:** Hans Hofmann.

**Dataset size:** 1,000 historical credit records.

**Input:** Numerical and categorical applicant attributes.

**Target:** Credit risk classification — good or bad credit risk.

**Cost assumption:** Misclassifying a high-risk applicant as lower risk is assigned five times the cost of the opposite error.

**Dataset link:** https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The dataset represents a historical benchmark and may contain outdated financial practices and demographic biases.

## Methodology

1. Data acquisition and validation
2. Exploratory data analysis
3. Numerical and categorical feature analysis
4. Sensitive attribute exclusion
5. Feature preprocessing
6. Training and test dataset separation
7. Baseline model development
8. Machine learning model comparison
9. Cross-validation and model selection
10. Probability calibration
11. Cost-sensitive threshold optimization
12. Held-out test evaluation
13. Subgroup error analysis
14. Model interpretability

## Machine Learning Models

- Dummy classifier — baseline
- Logistic regression
- Random forest classifier
- Calibrated classification model

Model selection was performed using training-set cross-validation. Threshold selection used calibrated out-of-fold training probabilities to avoid optimizing the decision threshold on the held-out test dataset.

## Results

The calibrated random forest model was selected through training-set cross-validation.

| Evaluation Metric | Result |
|---|---:|
| Test ROC-AUC | 0.796 |
| Average precision | 0.630 |
| Default classification threshold | 0.50 |
| Optimized classification threshold | 0.18 |
| Relative cost per record — default threshold | 0.896 |
| Relative cost per record — optimized threshold | 0.580 |
| Relative cost reduction | 35.3% |
| Recall at optimized threshold | 85.3% |
| False-positive rate at optimized threshold | 51.4% |

The optimized classification threshold reduced the assumed relative decision cost by approximately 35.3% compared with the default threshold of 0.50.

The model identified 85.3% of higher-risk records at the optimized threshold. However, the increased false-positive rate demonstrates an important trade-off between identifying risky applicants and incorrectly flagging lower-risk applicants.

These results highlight why classification thresholds should be evaluated against operational objectives rather than relying exclusively on predictive performance.

The reported costs are relative benchmark units, not actual financial losses or monetary savings.

## Results Visualization

### ROC and Precision-Recall Curves

![ROC and Precision-Recall Curves](reference_results/discrimination_curves.png)

These curves illustrate the model's ability to distinguish between higher-risk and lower-risk credit records.

### Cost-Sensitive Threshold Optimization

![Decision Cost at Each Threshold](reference_results/threshold_cost.png)

This visualization demonstrates how classification thresholds influence assumed decision costs and supports the evaluation of alternative operating thresholds.

## Responsible AI and Fairness Considerations

Sensitive attributes excluded from model training include:

- Age
- Combined personal status and sex
- Foreign-worker status

Age-based subgroup analysis is used to investigate differences in classification errors.

Excluding sensitive attributes does not guarantee fairness because other variables may act as proxies. Historical labels may also reflect existing institutional biases.

Subgroup results should therefore be interpreted cautiously, particularly when sample sizes are limited.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Google Colab
- Machine Learning
- Probability Calibration
- Statistical Analysis
- Cost-Sensitive Classification

## Run the Project Using Google Colab

The primary notebook analysis was executed using Google Colab.

1. Download `Credit_Risk_Intelligence_analysis.ipynb` from this repository.
2. Open https://colab.research.google.com/
3. Select **File → Upload notebook**.
4. Upload the downloaded notebook.
5. Select **Runtime → Run all**.
6. Review the generated analytical tables, visualizations, model evaluation metrics and threshold analysis.

The notebook is designed to retrieve the public dataset automatically.

If automatic retrieval fails, download `german.data` from the official UCI Machine Learning Repository and configure the notebook to use the downloaded dataset.

## Run Locally (Alternative)

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests
```

If automatic dataset retrieval fails:

```bash
python run.py --data PATH
```

## Repository Structure

```text
credit-risk-intelligence/
├── Credit_Risk_Intelligence_analysis.ipynb
├── README.md
├── run.py
├── requirements.txt
├── tests/
├── reference_results/
└── .github/
    └── workflows/
        └── check.yml
```

## Project Outputs

- Exploratory data analysis
- Credit risk distribution analysis
- Machine learning performance comparisons
- ROC and precision-recall curves
- Probability calibration analysis
- Cost-sensitive threshold analysis
- Subgroup error analysis
- Model feature importance
- CSV analytical results
- JSON evaluation metrics

Reference outputs were generated using the real public dataset.

## Limitations

- Relatively small historical dataset containing 1,000 records.
- Historical financial practices may not represent current lending environments.
- Potential demographic and institutional biases.
- Sensitive attribute exclusion does not eliminate proxy discrimination.
- Assumed misclassification costs may not reflect actual financial losses.
- Increased recall comes at the expense of a higher false-positive rate.
- External validation is required to assess broader generalizability.
- The model has not been validated for operational lending decisions.

## Future Improvements

- Validation using larger and more recent financial datasets
- Advanced gradient boosting models such as XGBoost and LightGBM
- SHAP-based model interpretability
- Advanced fairness evaluation
- Hyperparameter optimization
- Model drift monitoring
- Interactive credit risk analytics dashboard
- Model deployment using FastAPI and Streamlit

## Responsible Use

This independent educational portfolio project uses publicly available historical financial data.

It is intended to demonstrate machine learning, financial data analytics, model evaluation and responsible AI skills.

The model is not intended for real-world loan approvals, credit scoring, financial decisions or regulatory compliance.

Dataset owners retain their respective rights.

## Author

**Anurag Yadav**

M.Tech Bioinformatics | University of Hyderabad

Research interests: Data Science, Machine Learning, Artificial Intelligence, Predictive Analytics and Computational Biology.
