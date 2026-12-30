# Lending Club Credit Risk Project

This is a project I built for America on Tech (Tech 360) to look at credit risk using historical peer-to-peer loan data from Lending Club. The goal was to clean a massive dataset of nearly 1 million rows, figure out what actually makes a borrower likely to default, and train a model to catch those risky loans early.

## Summary of my project
* **The Goal:** Build a machine learning model to predict if a borrower will default (`early_default`).
* **The problem with the dataset** Only about 5.3% of the people in this dataset actually default. Because defaults are so rare, a lazy model could just guess "safe" every time, get 95% accuracy, and completely fail at its job.
* **My First attempt:** My first attempt at the model gave me an impossibly high score (a 0.96 ROC AUC). When I checked why, I realized the dataset had a massive case of data leakage. It included a column called `loan_status_Fully Paid`. In the real world, you obviously don't know if a loan is fully paid back when someone first applies for it! Leaving that in was like giving the model an answer key. 
* **The Fix:** I completely stripped out the `loan_status` variables, reducing direct outcome leakage. With the obvious loan-status leakage removed, my original run reported **0.71 ROC AUC**. That was the result of the original random-split experiment, not a verified result of the revised pipeline below.



## My process

### 1. Cleaning & preprocessing
* The original dataset contained 933,160 rows. I averaged the two FICO score columns into `fico_average`, retained the more specific sub-grade, and recorded whether a delinquency interval was available. A missing interval is not proof that a borrower has never been delinquent.
* I kept the loan issue date so that I could test the model on loans issued after the training period.

### 2. Training & evaluation
* The problem with a random split is that earlier and later loans can end up together. The revised script holds out the newest issue months by default; a stratified random split is still available for comparison.
* I restrict the model to candidate origination-time features, fit the imputer, scaler and one-hot encoder on the training set, and use class-weighted logistic regression for the imbalance.
* I report ROC AUC, average precision, precision and recall. The original score has not yet been reproduced with the revised pipeline. A larger coefficient does not demonstrate a causal effect.

## How to run it

Use Python 3.10–3.12. Obtain the original dataset (`lc_loan.csv`) through a source you are authorized to access. The raw and cleaned datasets are excluded from Git.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data_inspection.py
python data_preprocessing.py
python eda_analysis.py
python train_classification.py
# Optional: compare against a random split
python train_classification.py --split random
python -m unittest discover -s tests
```

The included figures are exploratory results from the original project, not holdout-model performance. This is an educational project, not a credit approval system. The dataset's provenance, feature availability at origination, and outcome maturity need further verification before any real-world use.
