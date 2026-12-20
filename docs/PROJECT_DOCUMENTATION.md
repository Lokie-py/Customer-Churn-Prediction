## Exploratory Data Analysis (EDA)

### Dataset Overview

- Total customers: 7,043
- Total columns: 21
- Customers who stayed: 5,174 (73.46%)
- Customers who churned: 1,869 (26.54%)

### Key Findings

1. **Customer Churn Distribution:** Approximately 26.54% of customers have churned, indicating a meaningful customer-retention challenge.

2. **Customer Tenure:** Customers who churned had an average tenure of 17.98 months, whereas customers who stayed had an average tenure of 37.57 months.

3. **Contract Type:** Month-to-month customers showed the highest churn rate (42.71%). One-year contracts had 11.27% churn, while two-year contracts had only 2.83%.

4. **Monthly Charges:** Customers who churned paid an average monthly charge of 74.44, compared with 61.27 for customers who stayed.

5. **Payment Method:** Electronic-check users had the highest churn rate (45.29%), while automatic credit-card users had the lowest (15.24%).

### Business Interpretation

- Newer customers may require additional engagement and retention efforts.
- Month-to-month customers could benefit from incentives to move to longer-term contracts.
- Higher monthly charges may be associated with increased churn.
- Electronic-check users may need further investigation to understand their higher churn rate.

These findings represent associations observed in the dataset and do not establish causation.

### EDA Conclusion

The analysis identified customer tenure, contract type, monthly charges, and payment method as potentially useful predictors of customer churn. These variables will be considered during feature preparation and model development.

## Model Interpretation and Feature Importance

### Random Forest Findings

The top three features based on Random Forest feature importance were:

1. Tenure
2. TotalCharges
3. MonthlyCharges

Other important features included contract type, internet service type and payment method.

This indicates that customer history, billing information and subscription characteristics contribute substantially to the model's predictions.

### Logistic Regression Findings

Positive coefficients were observed for features such as:

- Fiber optic internet
- Electronic check payment
- Paperless billing
- Streaming services

Negative coefficients were observed for:

- Two-year contracts
- Longer customer tenure
- One-year contracts
- Online security
- Tech support

These coefficients represent associations learned by the model, not causal relationships.

### Business Interpretation

The results suggest that customer retention efforts could focus on:

1. Customers with shorter tenure.
2. Customers using month-to-month contracts.
3. Customers with higher monthly charges.
4. Customers using electronic check payments.
5. Customers who do not have online security or technical support services.

These observations will be used to develop business recommendations.

## Model Evaluation and Comparison

Both Logistic Regression and Random Forest were evaluated using the same stratified 80:20 train-test split.

The test dataset contained 1,409 customer records.

### Evaluation Results

| Metric    | Logistic Regression | Random Forest |
| --------- | ------------------: | ------------: |
| Accuracy  |              73.88% |        76.30% |
| Precision |              50.52% |        54.02% |
| Recall    |              78.34% |        71.93% |
| F1-score  |              61.43% |        61.70% |
| ROC-AUC   |              0.8417 |        0.8366 |

### Confusion Matrix Analysis

**Logistic Regression**

- True Negatives: 748
- False Positives: 287
- False Negatives: 81
- True Positives: 293

**Random Forest**

- True Negatives: 806
- False Positives: 229
- False Negatives: 105
- True Positives: 269

### Interpretation

Random Forest achieved higher accuracy (76.30%) and precision (54.02%) than Logistic Regression. It also achieved a slightly higher F1-score.

However, Logistic Regression achieved higher recall (78.34%) and ROC-AUC (0.8417). It identified 293 actual churners compared with 269 identified by Random Forest.

For a customer retention application, recall is particularly important because failing to identify customers who may leave can result in lost business opportunities.

### Conclusion

Both models demonstrate useful predictive performance. Random Forest performs slightly better on accuracy, precision and F1-score, while Logistic Regression is better at identifying potential churners.

Therefore, the final model selection should consider the business cost of false negatives and false positives rather than relying on accuracy alone.

### Generated Evaluation Files

- `reports/logistic_regression_confusion_matrix.png`
- `reports/random_forest_confusion_matrix.png`
- `reports/roc_curve_comparison.png`
- `reports/evaluation_results.csv`

## Business Insights and Recommendations

Based on the Exploratory Data Analysis and machine learning results, the following business insights were identified.

### Insight 1: Customer Tenure and Churn

Customers who churned had an average tenure of 17.98 months, whereas retained customers had an average tenure of 37.57 months.

**Recommendation:** Introduce onboarding support, early-customer loyalty incentives and regular follow-ups to improve customer retention during the initial months.

### Insight 2: Monthly Charges and Churn

Customers who churned paid an average monthly charge of $74.44, compared with $61.27 for customers who stayed.

**Recommendation:** Review pricing plans and provide suitable discounts or affordable packages to customers who may be sensitive to service costs.

### Insight 3: Overall Churn Rate

Out of 7,043 customers, 1,869 customers churned, representing approximately 26.54% of the dataset.

**Recommendation:** Establish a customer-retention monitoring process that identifies potentially dissatisfied or high-risk customers before they leave.

### Insight 4: Long-Term Customer Retention

Customers who remained with the company had approximately twice the average tenure of customers who churned.

**Recommendation:** Develop long-term loyalty programs, renewal benefits and personalized engagement campaigns to encourage continued subscriptions.

### Insight 5: Predictive Customer Retention

The Logistic Regression and Random Forest models can estimate the probability of customer churn using historical customer information.

**Recommendation:** Integrate churn predictions into customer-retention workflows. Prioritize customers with higher predicted churn probabilities for follow-up, personalized offers and support.

### Overall Business Conclusion

The analysis indicates that customer tenure and monthly charges are important patterns associated with churn. The developed prediction system can help businesses identify customers who may be at risk and support more targeted retention strategies.

# Intelligent Customer Churn Prediction & Business Decision Support System

## 1. Project Overview

The Customer Churn Prediction System is a machine learning-based application designed to predict whether a customer is likely to discontinue a company's services.

The system uses historical customer information, machine learning classification models and a business rule-based recommendation module to support customer-retention decisions.

The application allows users to enter customer details, select a prediction model, obtain churn probabilities and view suggested retention actions.

## 2. Problem Statement

Customer churn is a major challenge for subscription-based businesses. Losing existing customers can affect revenue and business growth.

The objective of this project is to develop a predictive system that identifies customers who may leave a service so businesses can take appropriate retention measures.

## 3. Dataset Description

**Dataset:** IBM Telco Customer Churn

**Source:** Kaggle – https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Dataset statistics:

- Total customer records: 7,043
- Total columns: 21
- Input features used for modelling: 19
- Target variable: Churn

### Churn Distribution

| Customer category | Number of customers |
| ----------------- | ------------------: |
| No Churn          |               5,174 |
| Churn             |               1,869 |
| Total             |               7,043 |

The dataset contains customer demographics, subscribed services, contract details, billing information and churn status.

## 4. Data Cleaning and Preprocessing

The following data preparation steps were performed:

1. Loaded the original CSV dataset using Pandas.
2. Inspected the dataset structure, data types and missing values.
3. Converted the TotalCharges column from string to numeric format.
4. Identified 11 blank TotalCharges values.
5. All 11 blank values belonged to customers with zero tenure. These values were replaced with zero.
6. Checked for duplicate records. No duplicate rows were identified.
7. Retained customerID for traceability but excluded it from model training.
8. Converted the target variable into numerical labels:
   - No = 0
   - Yes = 1

### Final Cleaned Dataset

- Records: 7,043
- Columns: 21
- Missing values: 0
- Duplicate rows: 0

**Output:** `data/processed/cleaned_customer_churn.csv`

## 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer characteristics and identify patterns associated with churn.

### 5.1 Churn Distribution

- Customers who stayed: 5,174
- Customers who churned: 1,869
- Overall churn rate: 26.54%
- Customer retention rate: 73.46%

### 5.2 Average Customer Tenure

| Customer category | Average tenure |
| ----------------- | -------------: |
| No Churn          |   37.57 months |
| Churn             |   17.98 months |

Customers who churned had considerably shorter average tenure than customers who stayed.

### 5.3 Average Monthly Charges

| Customer category | Average monthly charges |
| ----------------- | ----------------------: |
| No Churn          |                  $61.27 |
| Churn             |                  $74.44 |

Customers who churned paid approximately $13.17 more per month on average.

### 5.4 Additional EDA Analysis

The following relationships were also explored using visualizations:

- Contract type and customer churn.
- Payment method and customer churn.
- Tenure and customer churn.
- Monthly charges and customer churn.
- Overall churn distribution.

## 6. Feature Engineering and Model Preparation

The dataset was separated into input features and the target variable.

- Input features: 19
- Target variable: Churn
- Customer identifier: Excluded

A stratified train-test split was used:

- Training data: 80%
- Testing data: 20%
- Random state: 42

| Dataset  | Records |
| -------- | ------: |
| Training |   5,634 |
| Testing  |   1,409 |

A preprocessing pipeline was used to handle numerical and categorical features.

Numerical features included tenure, SeniorCitizen, MonthlyCharges and TotalCharges.

Categorical features were transformed as part of the preprocessing pipeline before classification.

## 7. Machine Learning Models

Two classification algorithms were implemented.

### 7.1 Logistic Regression

Logistic Regression is a classification algorithm that estimates the probability of a customer belonging to a particular class.

It was used to predict whether a customer is likely to churn or stay.

### 7.2 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce predictions.

It was used as a second classification model to compare performance against Logistic Regression.

### Saved Models

- `models/logistic_regression.joblib`
- `models/random_forest.joblib`

Both saved models include their preprocessing pipelines.

## 8. Model Evaluation

Both models were evaluated using the same test dataset containing 1,409 records.

The following evaluation metrics were calculated:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

### 8.1 Performance Comparison

| Metric    | Logistic Regression | Random Forest |
| --------- | ------------------: | ------------: |
| Accuracy  |              73.88% |        76.30% |
| Precision |              50.52% |        54.02% |
| Recall    |              78.34% |        71.93% |
| F1-score  |              61.43% |        61.70% |
| ROC-AUC   |              0.8417 |        0.8366 |

### 8.2 Logistic Regression Confusion Matrix

|                 | Predicted No Churn | Predicted Churn |
| --------------- | -----------------: | --------------: |
| Actual No Churn |                748 |             287 |
| Actual Churn    |                 81 |             293 |

### 8.3 Random Forest Confusion Matrix

|                 | Predicted No Churn | Predicted Churn |
| --------------- | -----------------: | --------------: |
| Actual No Churn |                806 |             229 |
| Actual Churn    |                105 |             269 |

### 8.4 Evaluation Interpretation

Random Forest achieved higher accuracy, precision and F1-score.

Logistic Regression achieved higher recall and ROC-AUC.

Logistic Regression identified 293 actual churners, whereas Random Forest identified 269 actual churners.

Therefore, Logistic Regression may be preferable when identifying as many potential churners as possible is a business priority.

Neither model is universally superior. The final model selection depends on the business cost of false positives and false negatives.

### Generated Evaluation Reports

- `reports/logistic_regression_confusion_matrix.png`
- `reports/random_forest_confusion_matrix.png`
- `reports/roc_curve_comparison.png`
- `reports/evaluation_results.csv`

## 9. Model Interpretation

Feature importance and model coefficients were examined to understand which customer attributes influenced model predictions.

Random Forest feature importance was used to identify influential features.

Logistic Regression coefficients were used to examine the direction of associations between features and predicted churn.

The interpretation suggested that tenure, charges, contract-related features and certain subscribed services were important to model predictions.

These relationships describe model behaviour and do not establish that individual features directly cause customer churn.

Generated reports:

- `reports/random_forest_feature_importance.png`
- `reports/logistic_regression_coefficients.png`
- `reports/random_forest_feature_importance.csv`
- `reports/logistic_regression_coefficients.csv`

## 10. Streamlit Application

A web-based prediction interface was developed using Streamlit.

### Main Features

1. Selection between Logistic Regression and Random Forest.
2. Customer information input form.
3. Prediction of customer churn.
4. Churn probability display.
5. Suggested customer-retention actions.
6. Model performance comparison table.

### Prediction Workflow

1. The user selects a trained classification model.
2. Customer information is entered through the interface.
3. The application passes the input data to the selected model pipeline.
4. The model predicts the churn class and churn probability.
5. The application displays the prediction result.
6. A separate rule-based module generates suggested retention actions.

### Business Recommendation Module

The recommendation module uses predefined Python rules to suggest actions based on customer characteristics.

Examples include:

- Early-customer loyalty incentives.
- Long-term contract discounts.
- Pricing reviews.
- Automatic payment options.
- Online security service promotion.
- Technical support packages.

The churn prediction is generated by machine learning models, while retention recommendations are generated separately using business rules.

## 11. Application Testing

Four customer profiles were entered through the Streamlit interface.

| Test case            | Selected model      | Expected outcome | Actual result |
| -------------------- | ------------------- | ---------------- | ------------- |
| High-risk customer 1 | Logistic Regression | Churn            | Churn         |
| Low-risk customer 1  | Random Forest       | Stay             | Stay          |
| High-risk customer 2 | Logistic Regression | Churn            | Churn         |
| Low-risk customer 2  | Random Forest       | Stay             | Stay          |

### Observed Prediction Probabilities

| Test case            | Churn probability |
| -------------------- | ----------------: |
| High-risk customer 1 |            86.19% |
| Low-risk customer 1  |             3.61% |
| High-risk customer 2 |            85.46% |
| Low-risk customer 2  |             6.62% |

All four predictions matched the expected outcomes of the selected test profiles.

These tests demonstrate basic application functionality. They should not be interpreted as a measurement of general model accuracy.

## 12. Business Insights and Recommendations

### Insight 1: Customer Tenure

Customers who churned had an average tenure of 17.98 months, compared with 37.57 months for retained customers.

**Recommendation:** Introduce onboarding support, early-customer loyalty incentives and regular follow-ups.

### Insight 2: Monthly Charges

Customers who churned paid an average monthly charge of $74.44, compared with $61.27 for retained customers.

**Recommendation:** Review pricing plans and offer suitable discounts or affordable packages.

### Insight 3: Overall Churn Rate

Approximately 26.54% of customers in the dataset had churned.

**Recommendation:** Establish a customer-retention monitoring process to identify potentially dissatisfied customers.

### Insight 4: Long-Term Customer Retention

Retained customers had approximately twice the average tenure of customers who churned.

**Recommendation:** Develop loyalty programs and renewal benefits to encourage long-term subscriptions.

### Insight 5: Predictive Retention

The trained models can estimate the probability of customer churn using historical customer information.

**Recommendation:** Use churn predictions to prioritize customer follow-ups and personalized retention campaigns.

## 13. Project Limitations

- The models are trained on a historical Telco customer dataset.
- Predictions may not generalize to every company or customer population.
- Model performance depends on the quality and representativeness of the training data.
- Retention recommendations currently use predefined rules rather than a learned recommendation model.
- Predicted churn probabilities are estimates and are not guarantees of future customer behaviour.

## 14. Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── PROJECT_DOCUMENTATION.md
│
├── models/
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
│
├── notebooks/
│   └── 02_eda.ipynb
│
├── reports/
│   ├── logistic_regression_confusion_matrix.png
│   ├── random_forest_confusion_matrix.png
│   ├── roc_curve_comparison.png
│   ├── evaluation_results.csv
│   ├── random_forest_feature_importance.png
│   ├── logistic_regression_coefficients.png
│   ├── random_forest_feature_importance.csv
│   └── logistic_regression_coefficients.csv
│
├── src/
│   ├── clean_data.py
│   ├── evaluate_model.py
│   ├── inspect_data.py
│   ├── interpret_model.py
│   └── train_model.py
│
├── requirements.txt
└── .gitignore
```

## 15. How to Run the Project

### Step 1: Create and activate a virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit application

```bash
streamlit run app/app.py
```

### Step 4: Access the application

Open the local URL provided by Streamlit in your browser.

## 16. Conclusion

The project demonstrates an end-to-end machine learning workflow for customer churn prediction.

It includes dataset cleaning, exploratory data analysis, feature preprocessing, training and evaluation of two classification models, model interpretation and a Streamlit-based prediction interface.

The system combines machine learning predictions with rule-based retention recommendations to support business decision-making.

It can help businesses identify potentially high-risk customers and plan targeted customer-retention strategies.

## 17. Dataset and AI Assistance Disclosure

Dataset source: IBM Telco Customer Churn dataset, obtained through Kaggle.

The dataset's applicable licence and usage terms should be verified and acknowledged before redistribution.

AI assistance was used during parts of project development for explanations, debugging support, code guidance and documentation assistance. The implementation and outputs should be reviewed and understood by the project author.
