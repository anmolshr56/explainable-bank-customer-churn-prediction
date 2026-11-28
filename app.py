import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

from recommendations import generate_recommendations, risk_band


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Explainable Bank Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Prevent long decision labels (especially "Below threshold") from being clipped.
st.markdown(
    """<style>
    div[data-testid="stMetricValue"] {
        font-size: clamp(1.25rem, 2.0vw, 2.15rem);
        white-space: normal;
        overflow-wrap: anywhere;
    }
    </style>""",
    unsafe_allow_html=True,
)


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "final_xgb_pipeline.joblib"
THRESHOLD_PATH = BASE_DIR / "models" / "decision_threshold.json"


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# =========================================================
# LOAD DECISION THRESHOLD
# =========================================================

@st.cache_resource
def load_threshold():

    with open(THRESHOLD_PATH, "r") as file:
        config = json.load(file)

    return float(config["threshold"])


# =========================================================
# INPUT DOMAIN (from the training dataset schema)
# =========================================================

# The inference app does not need the raw training CSV. Keeping the input
# schema here allows the app to run without redistributing the source dataset.
GEOGRAPHY_OPTIONS = ["France", "Germany", "Spain"]
GENDER_OPTIONS = ["Female", "Male"]
INPUT_RANGES = {
    "CreditScore": (350.0, 850.0),
    "Age": (18.0, 92.0),
    "Tenure": (0, 10),
    "Balance": (0.0, 250898.09),
    "NumOfProducts": (1, 4),
    "EstimatedSalary": (11.58, 199992.48),
}


# =========================================================
# LOAD PROJECT RESOURCES
# =========================================================

model_pipeline = load_model()
selected_threshold = load_threshold()


# =========================================================
# EXTRACT PREPROCESSOR AND MODEL
# =========================================================

preprocessor = model_pipeline.named_steps["preprocessor"]
xgb_model = model_pipeline.named_steps["model"]


# =========================================================
# SHAP EXPLAINER
# =========================================================

@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(xgb_model)


explainer = load_explainer()


# =========================================================
# HEADER
# =========================================================

st.title("Bank Customer Churn Prediction")
st.caption("An Explainable Framework for Bank Customer Churn Prediction: Calibration Analysis, Threshold Selection, and Retention Decision Support")

st.write(
    "Predict customer churn risk, understand the main contributing "
    "factors, and generate transparent retention recommendations."
)

st.divider()


# =========================================================
# CUSTOMER INPUT SECTION
# =========================================================

st.subheader("Customer Information")

col1, col2 = st.columns(2)


# =========================================================
# LEFT COLUMN
# =========================================================

with col1:

    geography = st.selectbox("Geography", GEOGRAPHY_OPTIONS)

    gender = st.selectbox("Gender", GENDER_OPTIONS)

    credit_score = st.number_input(
        "Credit Score",
        min_value=INPUT_RANGES["CreditScore"][0],
        max_value=INPUT_RANGES["CreditScore"][1],
        value=650.0,
        step=1.0,
    )

    age = st.number_input(
        "Age",
        min_value=INPUT_RANGES["Age"][0],
        max_value=INPUT_RANGES["Age"][1],
        value=40.0,
        step=1.0,
    )

    tenure = st.number_input(
        "Tenure (years)",
        min_value=INPUT_RANGES["Tenure"][0],
        max_value=INPUT_RANGES["Tenure"][1],
        value=5,
        step=1,
    )


# =========================================================
# RIGHT COLUMN
# =========================================================

with col2:

    balance = st.number_input(
        "Balance",
        min_value=INPUT_RANGES["Balance"][0],
        max_value=INPUT_RANGES["Balance"][1],
        value=75000.0,
        step=1000.0,
    )

    num_of_products = st.number_input(
        "Number of Products",
        min_value=INPUT_RANGES["NumOfProducts"][0],
        max_value=INPUT_RANGES["NumOfProducts"][1],
        value=1,
        step=1,
    )

    has_cr_card = st.selectbox(
        "Has Credit Card",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )

    is_active_member = st.selectbox(
        "Is Active Member",
        [0, 1],
        format_func=lambda x:
        "Yes" if x == 1 else "No"
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        min_value=INPUT_RANGES["EstimatedSalary"][0],
        max_value=INPUT_RANGES["EstimatedSalary"][1],
        value=100000.0,
        step=1000.0,
    )


# =========================================================
# INPUT DATAFRAME
# =========================================================

input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Geography": [geography],
    "Gender": [gender],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [has_cr_card],
    "IsActiveMember": [is_active_member],
    "EstimatedSalary": [estimated_salary]
})


# =========================================================
# PREDICT BUTTON
# =========================================================

st.divider()

predict_button = st.button(
    "Predict Churn Risk",
    type="primary",
    use_container_width=True
)


# =========================================================
# MAIN PREDICTION FLOW
# =========================================================

if predict_button:

    # =====================================================
    # 1. CHURN PROBABILITY
    # =====================================================

    churn_probability = float(
        model_pipeline
        .predict_proba(input_data)[0, 1]
    )


    # =====================================================
    # 2. FINAL CLASSIFICATION
    # =====================================================

    prediction = int(
        churn_probability >= selected_threshold
    )


    # =====================================================
    # 3. RISK LEVEL
    # =====================================================

    risk_level = risk_band(
        score=churn_probability,
        decision_threshold=selected_threshold,
        high_threshold=0.75,
    )


    # =====================================================
    # 4. PREDICTION RESULT
    # =====================================================

    st.subheader("Prediction Result")

    result_col1, result_col2, result_col3 = st.columns(3)


    with result_col1:

        st.metric(
            "Churn Score (uncalibrated)",
            f"{churn_probability * 100:.2f}%"
        )


    with result_col2:

        st.metric(
            "Risk Level",
            risk_level
        )


    with result_col3:

        st.metric(
            "Decision Threshold",
            f"{selected_threshold:.2f}"
        )


    st.caption(
        "This score is produced by the raw XGBoost model; probability calibration "
        "has not been validated for this deployed artifact. The 0.55 threshold is "
        "the selected classification cutoff from the current out-of-fold grid. "
        "The 0.75 High band is a display rule, not an independently validated boundary."
    )


    # =====================================================
    # 5. PREDICTION MESSAGE
    # =====================================================

    if prediction == 1:

        st.error(
            "The customer is predicted to be at risk of churn."
        )

    else:

        st.success(
            "The customer is predicted to be less likely to churn."
        )


    # =====================================================
    # 6. SHAP EXPLANATION
    # =====================================================

    st.divider()

    st.subheader(
        "Why did the model make this prediction?"
    )


    # -----------------------------------------------------
    # Transform the input with the trained preprocessor
    # -----------------------------------------------------

    transformed_input = preprocessor.transform(
        input_data
    )


    # -----------------------------------------------------
    # Get processed feature names
    # -----------------------------------------------------

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )


    # -----------------------------------------------------
    # Calculate SHAP values
    # -----------------------------------------------------

    shap_values = explainer.shap_values(
        transformed_input
    )


    # -----------------------------------------------------
    # Current customer's SHAP values
    # -----------------------------------------------------

    customer_shap_values = shap_values[0]


    # =====================================================
    # 7. HUMAN-READABLE SHAP FEATURE NAMES
    # =====================================================

    def make_readable_feature_name(feature_name):

        # -------------------------------------------------
        # Numerical feature names
        # -------------------------------------------------

        if feature_name.startswith("numeric__"):

            name = feature_name.replace(
                "numeric__",
                ""
            )

            readable_names = {

                "CreditScore": "Credit Score",

                "Age": "Age",

                "Tenure": "Tenure",

                "Balance": "Balance",

                "NumOfProducts": "Number of Products",

                "HasCrCard": "Has Credit Card",

                "IsActiveMember": "Is Active Member",

                "EstimatedSalary": "Estimated Salary"
            }

            return readable_names.get(
                name,
                name
            )


        # -------------------------------------------------
        # Categorical feature names
        # -------------------------------------------------

        if feature_name.startswith(
            "categorical__"
        ):

            name = feature_name.replace(
                "categorical__",
                ""
            )


            # Geography
            if name.startswith(
                "Geography_"
            ):

                country = name.replace(
                    "Geography_",
                    ""
                )

                return (
                    f"Geography = {country}"
                )


            # Gender
            if name.startswith(
                "Gender_"
            ):

                gender_value = name.replace(
                    "Gender_",
                    ""
                )

                return (
                    f"Gender = {gender_value}"
                )


            return name


        return feature_name


    # -----------------------------------------------------
    # Convert processed names and display original input values
    # -----------------------------------------------------

    human_feature_names = [make_readable_feature_name(feature) for feature in feature_names]
    raw_customer = input_data.iloc[0].to_dict()

    def customer_value_for_feature(feature_name):
        """Map transformed feature name back to an understandable input value."""
        if feature_name.startswith("numeric__"):
            source_name = feature_name.replace("numeric__", "", 1)
            value = raw_customer.get(source_name)
            if value is None:
                return "—"
            try:
                number = float(value)
            except (TypeError, ValueError):
                return str(value)
            if source_name in {"CreditScore", "Age", "Tenure", "NumOfProducts"}:
                return f"{number:,.0f}"
            if source_name in {"Balance", "EstimatedSalary"}:
                return f"{number:,.2f}"
            if source_name in {"HasCrCard", "IsActiveMember"}:
                return "Yes" if number == 1 else "No"
            return f"{number:,.2f}"
        if feature_name.startswith("categorical__Geography_"):
            category = feature_name.replace("categorical__Geography_", "", 1)
            return "Selected" if str(raw_customer.get("Geography")) == category else "Not selected"
        if feature_name.startswith("categorical__Gender_"):
            category = feature_name.replace("categorical__Gender_", "", 1)
            return "Selected" if str(raw_customer.get("Gender")) == category else "Not selected"
        return "—"

    customer_input_values = [customer_value_for_feature(feature) for feature in feature_names]
    customer_shap_values = np.asarray(customer_shap_values, dtype=float).reshape(-1)

    # =====================================================
    # 8. SHAP EXPLANATION TABLE
    # =====================================================

    explanation = pd.DataFrame({
        "Feature": human_feature_names,
        "Customer value": customer_input_values,
        "SHAP_Value": customer_shap_values,
        "Absolute_SHAP": np.abs(customer_shap_values),
    })

    # -----------------------------------------------------
    # Sort by absolute SHAP importance
    # -----------------------------------------------------

    explanation = (
        explanation
        .sort_values(
            "Absolute_SHAP",
            ascending=False
        )
        .reset_index(drop=True)
    )


    # =====================================================
    # 9. TOP CONTRIBUTING FEATURES
    # =====================================================

    st.write(
        "Top contributing features:"
    )


    display_explanation = (
        explanation.head(8)[["Feature", "Customer value", "SHAP_Value"]]
        .copy()
        .rename(columns={"SHAP_Value": "SHAP contribution (raw margin)"})
    )
    display_explanation["SHAP contribution (raw margin)"] = display_explanation[
        "SHAP contribution (raw margin)"
    ].map(lambda value: f"{value:+.4f}")

    # Static HTML table is more reliable when printed/exported to PDF.
    st.table(display_explanation)
    st.caption(
        "Positive SHAP contributions push the model's raw score toward churn; "
        "negative contributions push it away. These are model-margin contributions, "
        "not percentage-point changes in churn probability."
    )


    # =====================================================
    # 10. SHAP WATERFALL PLOT
    # =====================================================

    shap_explanation = shap.Explanation(
        values=customer_shap_values,
        base_values=explainer.expected_value,
        # Do not label scaled values as though they were original customer inputs.
        data=None,
        feature_names=human_feature_names,
    )


    fig, ax = plt.subplots(
        figsize=(10, 6)
    )


    shap.plots.waterfall(

        shap_explanation,

        max_display=10,

        show=False
    )


    st.pyplot(
        fig,
        clear_figure=True
    )
    st.caption(
        "The waterfall shows feature contributions on the XGBoost raw-margin scale. "
        "Original customer input values are displayed in the table above."
    )


    plt.close(fig)


    # =====================================================
    # 11. SHAP-SUPPORTED RETENTION RECOMMENDATIONS
    # =====================================================

    st.divider()
    st.subheader("Retention Recommendations")

    profile = {
        "IsActiveMember": is_active_member,
        "NumOfProducts": num_of_products,
        "Balance": balance,
        "Tenure": tenure,
    }
    shap_by_feature = {
        str(row["Feature"]): float(row["SHAP_Value"])
        for _, row in explanation.iterrows()
    }
    recommendation_candidates, _ = generate_recommendations(
        profile=profile,
        shap_by_feature=shap_by_feature,
        prediction=prediction,
        score=churn_probability,
        threshold=selected_threshold,
        high_threshold=0.75,
    )

    for i, candidate in enumerate(recommendation_candidates[:3], start=1):
        st.write(f"**{i}. {candidate['Recommendation']}**")

    actionable_support = []
    for candidate in recommendation_candidates[:3]:
        value = candidate["SHAP_Value_Raw_Margin"]
        if pd.notna(value):
            actionable_support.append({
                "Action Trigger": candidate["Trigger"],
                "SHAP contribution (raw margin)": f"{value:+.4f}",
            })

    if actionable_support:
        st.caption(
            "Recommendations are linked to factors with positive contributions "
            "to the model output under the current heuristic rules."
        )
        st.table(pd.DataFrame(actionable_support))
    else:
        st.caption(
            "The recommendation is based on the overall predicted score because "
            "no additional actionable SHAP factor met the configured criteria."
        )


    # =====================================================
    # 17. MODEL INTERPRETATION NOTE
    # =====================================================

    st.caption(
        "SHAP values explain how input features contributed to the "
        "model's prediction. They represent model-based associations "
        "and should not be interpreted as causal effects."
    )