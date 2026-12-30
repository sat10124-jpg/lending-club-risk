import argparse
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

# Only use features that could reasonably be known at origination.
# Do not automatically include all remaining columns (repayments and recovery values leak outcomes).
ORIGINATION_FEATURES = [
    'loan_amnt', 'term', 'int_rate', 'installment', 'sub_grade',
    'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
    'purpose', 'dti', 'delinq_2yrs', 'fico_average', 'inq_last_6mths',
    'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc',
    'mths_since_last_delinq', 'has_delinq_history'
]

def split_data(df, split='time'):
    features = [col for col in ORIGINATION_FEATURES if col in df.columns]
    if not features:
        raise ValueError("No origination features found in the dataset.")
    if not df['early_default'].isin([0, 1]).all():
        raise ValueError("early_default must contain only binary 0/1 values.")
    X, y = df[features], df['early_default'].astype(int)

    # First split the dataset; nothing about the test set should influence preprocessing.
    if split == 'random':
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    if 'issue_d' not in df.columns:
        raise ValueError("Run preprocessing again to retain issue_d, or explicitly use --split random.")
    dates = pd.to_datetime(df['issue_d'], format='mixed', errors='coerce')
    if dates.isna().any():
        raise ValueError("Some loan issue dates are missing or invalid; inspect them before time-based evaluation.")
    months = dates.dt.to_period('M')
    cutoff = months.sort_values().iloc[int(0.8 * len(months))]
    train = months < cutoff
    test = ~train
    if not train.any() or not test.any():
        raise ValueError("Not enough distinct issue months for a chronological split.")
    print(f"Holdout begins: {cutoff} (all loans in that month and later)")
    return X[train], X[test], y[train], y[test]

def make_model(X_train):
    numeric = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]

    # Fit the imputer, scaler, and one-hot encoder on training data only.
    numeric_steps = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_steps = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])
    prep = ColumnTransformer([
        ('numeric', numeric_steps, numeric),
        ('categorical', categorical_steps, categorical)
    ])
    return Pipeline([
        ('preprocess', prep),
        ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='lc_loan_clean.csv')
    parser.add_argument('--split', choices=['time', 'random'], default='time')
    args = parser.parse_args()
    print("Loading cleaned dataset...")
    X_train, X_test, y_train, y_test = split_data(pd.read_csv(args.data), args.split)
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both splits must contain default and non-default loans.")
    print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}")
    print(f"Test default rate: {y_test.mean():.2%}")
    pipeline = make_model(X_train)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, pipeline.predict(X_test), zero_division=0))
    print(f"ROC AUC Score: {roc_auc_score(y_test, probabilities):.4f}")
    print(f"Average Precision: {average_precision_score(y_test, probabilities):.4f}")
    names = pipeline.named_steps['preprocess'].get_feature_names_out()
    coefs = pipeline.named_steps['model'].coef_[0]
    coefficients = pd.DataFrame({'Feature': names, 'Coefficient': coefs})
    coefficients['Abs_Coef'] = coefficients['Coefficient'].abs()
    print("\nTOP 10 LARGEST MODEL COEFFICIENTS (associations, not causal effects):")
    print(coefficients.sort_values(by='Abs_Coef', ascending=False).head(10))

if __name__ == '__main__':
    main()
