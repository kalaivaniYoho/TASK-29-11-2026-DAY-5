# Customer Churn Prediction - Final Report

## Problem
Predict customers who are likely to discontinue their telecom services.

## Data
The Telco Customer Churn dataset was divided into 80% training and 20% testing data.

## Method
Performed EDA, created four new features and compared Logistic Regression, Random Forest and XGBoost using five-fold cross-validation. The best two models were tuned using RandomizedSearchCV.

## Results
Best model: Random Forest
ROC-AUC: 0.8435
F1 Score: 0.6305

Confusion Matrix:
803  232
 95  279

The model identified 279 out of 374 actual churners.

## Top 5 Important Features
1. Contract - Contract type helps identify customer retention risk.
2. InternetService - Internet service type relates to churn risk.
3. Tenure - Customer relationship duration is important.
4. TenureGroup - Groups customers by relationship duration.
5. TotalCharges - Reflects overall customer spending.

## Limitations
The model may produce false positives and may not generalize to future customers. Feature importance does not establish causation.

## Recommendations
Focus retention offers on high-risk customers and monitor model performance regularly.

The trained model was saved using joblib, and customer predictions were exported to predictions.csv.
