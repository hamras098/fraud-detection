# src/train_model.py
import os
import numpy as np
import joblib
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from data_prep import load_and_prep

DATA_PATH = 'data/creditcard.csv'
MODEL_PATH = 'models/model.joblib'

os.makedirs('models', exist_ok=True)

print("Loading data...")
X_train, X_test, y_train, y_test, scaler, features = load_and_prep(DATA_PATH)

print("Balancing data with SMOTE...")
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

print("Training model...")
model = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
model.fit(X_res, y_res)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))
print("ROC AUC:", roc_auc_score(y_test, y_proba))

joblib.dump({'model': model, 'scaler': scaler, 'features': features}, MODEL_PATH)
print(f"\n✅ Model saved to {MODEL_PATH}")
