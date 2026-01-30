A machine learning project for predicting bankruptcy using financial indicators.
This project demonstrates data cleaning, feature engineering, model training, and hyperparameter tuning using Logistic Regression.

bankruptcy/
│── data/
│     └── bankruptcy_data.csv
│
│── saved_models/
│     └── best_logistic_model.joblib
│
│── train.py
│── requirements.txt
│── README.md

Model Overview
This project builds a binary classification model to predict bankruptcy (0 = Healthy, 1 = Bankrupt) using:

ROA

ROE

Debt Ratio

Current Ratio

Asset Turnover

The main model used is Logistic Regression, with both baseline and tuned versions

Features
Data loading & preprocessing

Handling imbalanced data

Pipeline with scaling and encoding

Baseline Logistic Regression model

Hyperparameter tuning with GridSearchCV

Saving the best model

Model evaluation (accuracy, F1, ROC AUC, PR AUC)

How to Run?
Install dependencies:
pip install -r requirements.txt


Run the training script:
python train.py


After running, the best model will be saved in saved_models/best_logistic_model.joblib


Dataset location : data/bankruptcy_data.csv

