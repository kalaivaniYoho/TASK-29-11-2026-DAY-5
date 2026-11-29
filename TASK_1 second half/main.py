import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.metrics import roc_auc_score, f1_score, roc_curve
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

df = pd.read_csv('../TASK_1 first half/train.csv')

def add_features(df):
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    df['TenureGroup'] = pd.cut(
        df['tenure'], [-1, 12, 24, 48, 72],
        labels=['New', 'Early', 'Regular', 'Long-term']
    )

    df['SpendPerMonth'] = df['TotalCharges'] / df['tenure'].replace(0, 1)

    services = ['PhoneService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV',
                'StreamingMovies']

    df['ServiceCount'] = (df[services] == 'Yes').sum(axis=1)
    df['AnnualSpend'] = df['MonthlyCharges'] * 12

    return df.drop(columns=['customerID', 'Churn'], errors='ignore')

X = add_features(df)
y = df['Churn'].map({'Yes': 1, 'No': 0})

numeric = X.select_dtypes(include='number').columns
categorical = X.select_dtypes(exclude='number').columns

preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical)
])

weight = (y == 0).sum() / (y == 1).sum()

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    'XGBoost': XGBClassifier(
        scale_pos_weight=weight, random_state=42,
        eval_metric='logloss', n_jobs=2
    )
}

params = {
    'Logistic Regression': {
        'model__C': [0.01, 0.1, 1, 10]
    },
    'Random Forest': {
        'model__n_estimators': [100, 150, 200],
        'model__max_depth': [5, 10, None]
    },
    'XGBoost': {
        'model__n_estimators': [100, 150, 200],
        'model__max_depth': [3, 5, 7],
        'model__learning_rate': [0.01, 0.05, 0.1]
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

pipelines = {}
scores = {}

for name, model in models.items():
    pipe = Pipeline([
        ('preprocessing', preprocessor),
        ('model', model)
    ])

    pipelines[name] = pipe
    result = cross_validate(pipe, X, y, cv=cv, scoring='roc_auc')
    scores[name] = result['test_score'].mean()

best_two = sorted(scores, key=scores.get, reverse=True)[:2]

for name in best_two:
    print('Tuning:', name)

    search = RandomizedSearchCV(
        pipelines[name], params[name],
        n_iter=4, cv=cv, scoring='roc_auc',
        random_state=42
    )

    search.fit(X, y)
    pipelines[name] = search.best_estimator_

results = []
probabilities = {}

for name, pipe in pipelines.items():
    prob = cross_val_predict(
        pipe, X, y, cv=cv, method='predict_proba'
    )[:, 1]

    probabilities[name] = prob

    auc = roc_auc_score(y, prob)
    f1 = f1_score(y, prob >= 0.5)

    results.append([name, auc, f1])

    fpr, tpr, _ = roc_curve(y, prob)
    plt.plot(fpr, tpr, label=f'{name} ({auc:.3f})')

plt.plot([0, 1], [0, 1], '--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Model ROC Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('roc_comparison.png')
plt.close()

results = pd.DataFrame(
    results, columns=['Model', 'ROC-AUC', 'F1']
).sort_values('ROC-AUC', ascending=False)

results.round(4).to_csv('model_comparison.csv', index=False)
print(results.round(4).to_string(index=False))

best_name = results.iloc[0]['Model']
best_model = pipelines[best_name]
best_model.fit(X, y)

fpr, tpr, thresholds = roc_curve(y, probabilities[best_name])
threshold = float(max(thresholds[tpr >= 0.75]))

print('Best model:', best_name)
print('Selected threshold:', round(threshold, 4))

importance = permutation_importance(
    best_model, X, y, scoring='roc_auc',
    n_repeats=3, random_state=42
)

features = pd.Series(
    importance.importances_mean, index=X.columns
).sort_values(ascending=False)

features.head(10).sort_values().plot(kind='barh')
plt.title('Feature Importance')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()

print('Top 5 features:')
print(features.head(5))

features.to_csv('feature_importance.csv')

joblib.dump({
    'model': best_model,
    'threshold': threshold,
    'name': best_name
}, 'selected_model.joblib')
