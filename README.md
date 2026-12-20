# Intelligent Customer Churn Prediction & Business Decision Support System

A machine learning-based application that predicts customer churn using Logistic Regression and Random Forest, estimates churn probability, and provides rule-based customer-retention recommendations.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who may discontinue their services helps businesses take preventive retention measures.

This project uses historical customer data to build predictive classification models and provides an interactive Streamlit application for customer churn analysis.

## Key Features

- Customer dataset cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Feature engineering and preprocessing pipelines.
- Logistic Regression and Random Forest classification models.
- Model evaluation using Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Confusion matrix and ROC curve visualizations.
- Feature importance and model coefficient analysis.
- Interactive Streamlit prediction application.
- Churn probability estimation.
- Rule-based customer-retention recommendations.

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- Total customer records: 7,043
- Total columns: 21
- Input features used: 19
- Target variable: Churn

The dataset contains customer demographics, services, contract information and billing details.

## Model Performance

Both models were evaluated using a stratified 80:20 train-test split.

| Metric    | Logistic Regression | Random Forest |
| --------- | ------------------: | ------------: |
| Accuracy  |              73.88% |        76.30% |
| Precision |              50.52% |        54.02% |
| Recall    |              78.34% |        71.93% |
| F1-score  |              61.43% |        61.70% |
| ROC-AUC   |              0.8417 |        0.8366 |

Random Forest achieved higher accuracy, precision and F1-score, while Logistic Regression achieved higher recall and ROC-AUC.

The model selection depends on the business objective and the relative cost of false positives and false negatives.

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost (installed in the project environment)
- Joblib
- Streamlit

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   └── PROJECT_DOCUMENTATION.md
├── models/
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
├── notebooks/
│   └── 02_eda.ipynb
├── reports/
│   ├── logistic_regression_confusion_matrix.png
│   ├── random_forest_confusion_matrix.png
│   ├── roc_curve_comparison.png
│   └── evaluation_results.csv
├── src/
│   ├── clean_data.py
│   ├── evaluate_model.py
│   ├── inspect_data.py
│   ├── interpret_model.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Lokie-py/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app/app.py
```

Streamlit will provide a local URL to open the application in your browser.

## Application Workflow

1. Select Logistic Regression or Random Forest.
2. Enter the customer's information.
3. Generate a churn prediction.
4. View the predicted churn probability.
5. Review suggested customer-retention actions.
6. Compare model performance.

## Business Recommendations

The system provides rule-based retention suggestions such as:

- Early-customer loyalty incentives.
- Long-term contract discounts.
- Pricing plan reviews.
- Automatic payment options.
- Online security and technical support offers.

**Note:** Machine learning models generate churn predictions. Retention recommendations are generated separately using predefined business rules.

## Documentation

Detailed project methodology, data preparation, EDA findings, model evaluation, interpretation, testing and limitations are available in:

`docs/PROJECT_DOCUMENTATION.md`

## Limitations

- Predictions are based on historical Telco customer data.
- Results may not generalize to every business.
- Churn probabilities are estimates, not guarantees.
- Retention recommendations currently use predefined rules.

## Dataset and AI Assistance Disclosure

The project uses the IBM Telco Customer Churn dataset obtained through Kaggle. Refer to the original dataset page for its applicable licence and usage terms.

AI assistance was used during parts of development for explanations, debugging guidance, code assistance and documentation. The project implementation and outputs have been reviewed as part of the development process.

## Author

Developed as part of an internship project on Intelligent Customer Churn Prediction and Business Decision Support.
