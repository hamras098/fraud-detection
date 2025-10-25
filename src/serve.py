# src/serve.py
from flask import Flask, request, jsonify
import pandas as pd
import joblib

MODEL_PATH = 'models/model.joblib'

app = Flask(__name__)
bundle = joblib.load(MODEL_PATH)
model = bundle['model']
scaler = bundle['scaler']
features = bundle['features']

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'transactions' not in data:
        return jsonify({'error': 'send JSON with key "transactions"'}), 400

    df = pd.DataFrame(data['transactions'])
    if 'Amount' in df.columns and 'Amount_scaled' in features:
        df['Amount_scaled'] = scaler.transform(df[['Amount']])
        df.drop(columns=['Amount'], inplace=True)
    df = df.reindex(columns=features, fill_value=0)

    proba = model.predict_proba(df)[:, 1]
    pred = model.predict(df)

    return jsonify({'results': [
        {'pred': int(p), 'probability': float(pr)} for p, pr in zip(pred, proba)
    ]})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
