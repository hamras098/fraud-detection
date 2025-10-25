# src/data_prep.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_prep(csv_path):
    df = pd.read_csv(csv_path)

    # create hour feature if "Time" exists
    if 'Time' in df.columns:
        df['hour'] = ((df['Time'] // 3600) % 24).astype(int)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    X = df.drop(columns=[c for c in ['Class', 'Time'] if c in df.columns])
    y = df['Class']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    if 'Amount' in X_train.columns:
        X_train['Amount_scaled'] = scaler.fit_transform(X_train[['Amount']])
        X_test['Amount_scaled'] = scaler.transform(X_test[['Amount']])
        X_train.drop(columns=['Amount'], inplace=True)
        X_test.drop(columns=['Amount'], inplace=True)

    return X_train, X_test, y_train, y_test, scaler, X_train.columns.tolist()
