import pandas as pd
import joblib
import sys

saved = joblib.load('../TASK_1 second half/selected_model.joblib')
model = saved['model']
threshold = saved['threshold']

df = pd.read_csv(sys.argv[1])

data = df.copy()
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')

data['TenureGroup'] = pd.cut(
    data['tenure'], [-1, 12, 24, 48, 72],
    labels=['New', 'Early', 'Regular', 'Long-term']
)

data['SpendPerMonth'] = data['TotalCharges'] / data['tenure'].replace(0, 1)

services = ['PhoneService', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport', 'StreamingTV',
            'StreamingMovies']

data['ServiceCount'] = (data[services] == 'Yes').sum(axis=1)
data['AnnualSpend'] = data['MonthlyCharges'] * 12

X = data.drop(columns=['customerID', 'Churn'], errors='ignore')

prob = model.predict_proba(X)[:, 1]

results = pd.DataFrame({
    'customerID': df['customerID'],
    'ChurnProbability': prob.round(4),
    'Prediction': ['Yes' if p >= threshold else 'No' for p in prob]
})

results.to_csv('predictions.csv', index=False)
print(results.head())
