import pandas as pd
import joblib
import subprocess
import sys
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

test = pd.read_csv('../TASK_1 first half/test.csv')
test.drop(columns='Churn').to_csv('new_customers.csv', index=False)

subprocess.run([sys.executable, 'predict_new.py', 'new_customers.csv'], check=True)

results = pd.read_csv('predictions.csv')
y = test['Churn'].map({'Yes': 1, 'No': 0})
pred = results['Prediction'].map({'Yes': 1, 'No': 0})

saved = joblib.load('../TASK_1 second half/selected_model.joblib')

print('Best model:', saved['name'])
print('ROC-AUC:', roc_auc_score(y, results['ChurnProbability']))
print('F1:', f1_score(y, pred))
print('Confusion matrix:')
print(confusion_matrix(y, pred))
