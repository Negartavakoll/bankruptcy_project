# train.py
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, precision_recall_curve, auc)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# 1) Load dataset
# -------------------------
DATA_PATH = "data/bankruptcy_data.csv"
df = pd.read_csv(DATA_PATH)
print("Loaded data shape:", df.shape)
print(df.head())

# -------------------------
# 2) Basic EDA / target
# -------------------------
# assume target column is named 'target' or 'Bankrupt' - adapt if necessary
target_col = None
for candidate in ["target", "Target", "Bankrupt", "bankrupt", "Bankruptcy", "is_bankrupt"]:
    if candidate in df.columns:
        target_col = candidate
        break
if target_col is None:
    raise ValueError("No target column found. Rename your label column to 'target' or 'Bankrupt'.")

print("Target column:", target_col)
print(df[target_col].value_counts())

# -------------------------
# 3) Split features / target
# -------------------------
X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

# simple train/test split with stratify (important for imbalance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train/test shapes:", X_train.shape, X_test.shape)

# -------------------------
# 4) Choose numeric / categorical cols
# -------------------------
numeric_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
print("Numeric cols:", numeric_cols)
print("Categorical cols:", cat_cols)

# -------------------------
# 5) Build preprocessing + model pipeline
# -------------------------
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])
cat_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))

])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', cat_transformer, cat_cols)
], remainder='drop')

# Logistic Regression baseline (with balanced class weight)
clf = Pipeline(steps=[
    ('preproc', preprocessor),
    ('clf', LogisticRegression(solver='liblinear', class_weight='balanced', random_state=42))
])

# -------------------------
# 6) Train baseline
# -------------------------
clf.fit(X_train, y_train)
print("Baseline trained.")

# -------------------------
# 7) Evaluate
# -------------------------
def evaluate_model(model, X_test, y_test, name="model"):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"=== Results for {name} ===")
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_proba))
    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title(f"Confusion Matrix ({name})")
    plt.show()
    # Precision-Recall AUC
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)
    print("PR AUC:", pr_auc)
    return {"y_pred": y_pred, "y_proba": y_proba, "roc_auc": roc_auc_score(y_test, y_proba), "pr_auc": pr_auc}

res = evaluate_model(clf, X_test, y_test, name="LogisticBaseline")

# -------------------------
# 8) Hyperparameter tuning (GridSearchCV)
# -------------------------
param_grid = {
    'clf__C': [0.01, 0.1, 1, 10],
    'clf__penalty': ['l1', 'l2'],
    # if many features, might add 'clf__solver':['liblinear','saga'] etc.
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(clf, param_grid, scoring='roc_auc', cv=cv, n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_)
best_model = grid.best_estimator_

# evaluate best model
res_best = evaluate_model(best_model, X_test, y_test, name="LogisticBest")

# -------------------------
# 9) Feature importance (coefficients)
# -------------------------
# We need feature names after preprocessing
preproc = best_model.named_steps['preproc']
# get transformed feature names
num_features = numeric_cols
cat_features = []
if len(cat_cols) > 0:
    cat_features = list(best_model.named_steps['preproc'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols))
feature_names = num_features + cat_features

coefs = best_model.named_steps['clf'].coef_[0]
feat_imp = pd.DataFrame({"feature": feature_names, "coef": coefs})
feat_imp['abs_coef'] = feat_imp['coef'].abs()
feat_imp = feat_imp.sort_values(by='abs_coef', ascending=False)
print(feat_imp.head(20))

# -------------------------
# 10) Save best model + preprocessing (joblib)
# -------------------------
os.makedirs("saved_models", exist_ok=True)
joblib.dump(best_model, "saved_models/best_logistic_model.joblib")
print("Saved best model to saved_models/best_logistic_model.joblib")

# -------------------------
# 11) Quick predict function demo (single sample)
# -------------------------
def predict_single(sample_dict):
    mdl = joblib.load("saved_models/best_logistic_model.joblib")
    # sample_dict should contain same keys as X columns
    sample_df = pd.DataFrame([sample_dict])
    pred_proba = mdl.predict_proba(sample_df)[:,1][0]
    pred_label = mdl.predict(sample_df)[0]
    return pred_label, pred_proba

# example usage (take a row from test set)
example_row = X_test.iloc[0].to_dict()
label, prob = predict_single(example_row)
print("Example true label:", y_test.iloc[0], "pred:", label, "prob:", prob)
