# src/evaluate.py
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, auc, roc_auc_score
from data_prep import load_and_prep

DATA_PATH = 'data/creditcard.csv'
MODEL_PATH = 'models/model.joblib'

print("Loading model and data...")
bundle = joblib.load(MODEL_PATH)
model = bundle['model']
scaler = bundle['scaler']
features = bundle['features']

_, X_test, _, y_test, _, _ = load_and_prep(DATA_PATH)
X_test = X_test.reindex(columns=features, fill_value=0)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred, digits=4))
print("ROC AUC:", roc_auc_score(y_test, y_proba))

cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()

precision, recall, _ = precision_recall_curve(y_test, y_proba)
plt.plot(recall, precision)
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()

print("PR AUC:", auc(recall, precision))
