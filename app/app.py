import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction", page_icon="📊", layout="wide"
)


# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation_results.csv"


# --------------------------------------------------
# 3. LOAD TRAINED MODELS
# --------------------------------------------------


@st.cache_resource
def load_models():

    logistic_model = joblib.load(MODEL_DIR / "logistic_regression.joblib")

    random_forest_model = joblib.load(MODEL_DIR / "random_forest.joblib")

    return {"Logistic Regression": logistic_model, "Random Forest": random_forest_model}


try:
    models = load_models()
except Exception as error:
    st.error(f"Unable to load models: {error}")
    st.stop()


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.title("📊 Customer Churn Prediction System")

st.write(
    "An intelligent machine learning application "
    "that predicts customer churn using historical "
    "customer information."
)

st.divider()


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.header("Model Configuration")

selected_model_name = st.sidebar.selectbox(
    "Select Prediction Model", ["Logistic Regression", "Random Forest"]
)

selected_model = models[selected_model_name]

st.sidebar.success(f"Selected Model: {selected_model_name}")

st.sidebar.info("Enter the customer's information to generate " "a churn prediction.")


# --------------------------------------------------
# 6. CUSTOMER INPUT FORM
# --------------------------------------------------

st.header("Enter Customer Information")

with st.form("customer_form"):

    # CUSTOMER DETAILS
    st.subheader("Basic Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:
        partner = st.selectbox("Has Partner?", ["Yes", "No"])

    col1, col2 = st.columns(2)

    with col1:
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

    with col2:
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12)

    st.divider()

    # SERVICES
    st.subheader("Subscribed Services")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

        multiple_lines = st.selectbox(
            "Multiple Lines", ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security", ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup", ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection", ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support", ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV", ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies", ["Yes", "No", "No internet service"]
        )

    st.divider()

    # BILLING INFORMATION
    st.subheader("Contract and Billing")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract Type", ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=18.25,
            max_value=118.75,
            value=70.0,
            step=0.5,
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=10.0,
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn", use_container_width=True
    )


# --------------------------------------------------
# 7. PREDICTION
# --------------------------------------------------

if submitted:

    customer_data = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )

    # Predict customer churn.
    prediction = selected_model.predict(customer_data)[0]

    # Get churn probability.
    probability = selected_model.predict_proba(customer_data)[0][1]

    churn_percentage = probability * 100

    st.divider()

    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Churn Probability", f"{churn_percentage:.2f}%")

    with col2:
        st.metric("Selected Model", selected_model_name)

    st.progress(float(probability))

    if prediction == 1:

        st.error("⚠️ Prediction: Customer is likely to churn.")

        st.subheader("Suggested Retention Actions")

        recommendations = []

        if tenure <= 12:
            recommendations.append("Offer an early-customer loyalty incentive.")

        if contract == "Month-to-month":
            recommendations.append("Offer a suitable long-term contract discount.")

        if monthly_charges >= 70:
            recommendations.append(
                "Review the customer's plan and offer a suitable pricing option."
            )

        if payment_method == "Electronic check":
            recommendations.append("Offer convenient automatic payment options.")

        if online_security == "No":
            recommendations.append(
                "Explain the benefits of the online security service."
            )

        if tech_support == "No":
            recommendations.append("Consider offering a technical support package.")

        if not recommendations:
            recommendations.append(
                "Contact the customer and understand their service experience."
            )

        for recommendation in recommendations:
            st.write(f"• {recommendation}")

    else:

        st.success("✅ Prediction: Customer is likely to stay.")

        st.write(
            "Continue providing good service and "
            "maintain regular customer engagement."
        )

    st.caption(
        "Predictions are estimates from historical data, "
        "not guarantees of future customer behaviour."
    )


# --------------------------------------------------
# 8. MODEL PERFORMANCE
# --------------------------------------------------

st.divider()

st.header("Model Performance Comparison")

if REPORT_PATH.exists():

    results = pd.read_csv(REPORT_PATH, index_col=0)

    st.dataframe(results.style.format("{:.4f}"), use_container_width=True)

else:
    st.info("Evaluation results file was not found.")


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption("Customer Churn Prediction System | " "Machine Learning Internship Project")
