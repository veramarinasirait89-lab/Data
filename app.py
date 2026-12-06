
import streamlit as st
import joblib
from pathlib import Path
from preprocessing import preprocess_input, education_mapping

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Census Income Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).parent /
        "final_income_model.joblib"
    )

    return joblib.load(model_path)

artifact = load_model()

model = artifact['model']
feature_columns = artifact['feature_columns']

# ==========================================
# 3. HEADER
# ==========================================

st.title("📊 Census Income Prediction")

st.caption(
    "Dream Team | Data Science Final Project"
)

st.write(
    "Predict annual income based on "
    "demographic and employment information."
)

# ==========================================
# 4. MODEL INFORMATION
# ==========================================

m1, m2, m3 = st.columns(3)

m1.metric("Algorithm", artifact['model_name'])
m2.metric("Test Accuracy", "81%")
m3.metric("Total Features", len(feature_columns))

st.divider()

# ==========================================
# 5. CATEGORY OPTIONS
# ==========================================

def get_options(prefix):

    return [
        col[len(prefix) + 1:]
        for col in feature_columns
        if col.startswith(prefix + "_")
    ]

# ==========================================
# 6. USER INPUT FORM
# ==========================================

with st.form("income_form"):

    st.subheader("Personal Information")

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=17,
            max_value=90,
            value=35
        )

        education = st.selectbox(
            "Education",
            list(education_mapping.keys())
        )

        relationship = st.selectbox(
            "Relationship",
            get_options("Relationship")
        )

    with col2:

        gender = st.selectbox(
            "Gender",
            get_options("Gender")
        )

        marital_status = st.selectbox(
            "Marital Status",
            get_options("Marital Status")
        )

    st.divider()

    st.subheader("Employment Information")

    col3, col4 = st.columns(2)

    with col3:

        workclass = st.selectbox(
            "Workclass",
            get_options("Workclass")
        )

        hours = st.number_input(
            "Working Hours per Week",
            min_value=1,
            max_value=99,
            value=40
        )

    with col4:

        occupation = st.selectbox(
            "Occupation",
            get_options("Occupation")
        )

    submitted = st.form_submit_button(
        "Predict Income",
        type="primary",
        use_container_width=True
    )

# ==========================================
# 7. PREPROCESSING AND PREDICTION
# ==========================================

if submitted:

    input_data = {
        'Age': age,
        'Hours per Week': hours,
        'Education': education,
        'Workclass': workclass,
        'Marital Status': marital_status,
        'Occupation': occupation,
        'Relationship': relationship,
        'Gender': gender
    }

    processed_data = preprocess_input(
        input_data,
        feature_columns
    )

    prediction = model.predict(
        processed_data
    )[0]

    probability = dict(zip(
        model.classes_,
        model.predict_proba(processed_data)[0]
    ))

    # ======================================
    # 8. PREDICTION RESULT
    # ======================================

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.success(
            "Predicted Annual Income: > $50,000"
        )

    else:

        st.info(
            "Predicted Annual Income: ≤ $50,000"
        )

    col5, col6 = st.columns(2)

    with col5:

        st.metric(
            "Income ≤ $50K",
            f"{probability[0]:.2%}"
        )

        st.progress(float(probability[0]))

    with col6:

        st.metric(
            "Income > $50K",
            f"{probability[1]:.2%}"
        )

        st.progress(float(probability[1]))

    with st.expander("View Input Data"):
        st.json(input_data)

    with st.expander("View Preprocessed Data"):
        st.dataframe(processed_data)

# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "Educational demonstration only. "
    "Model scores are not calibrated probabilities. "
    "Not intended for employment or lending decisions."
)

st.caption(
    "Developed by Dream Team | "
    "Census Income Classification"
)
