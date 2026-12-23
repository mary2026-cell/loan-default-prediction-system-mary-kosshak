
import streamlit as st
import joblib
import pandas as pd

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Loan Approval Prediction System",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# LOAD MODEL AND PREPROCESSING FILES
# ==========================================

model = joblib.load("loan_default_model.pkl")
scaler = joblib.load("loan_scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F0F4FA;
}

.hero {
    background: linear-gradient(
        120deg,
        #071B33 0%,
        #123F70 55%,
        #087E8B 100%
    );
    padding: 45px 30px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 30px;
    border-bottom: 5px solid #F5C451;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero h3 {
    color: #5EF0D2;
}

.hero p {
    color: #F5D88B;
}
</style>

<div class="hero">
    <div style="font-size:55px;">🏛️</div>
    <h1>Loan Approval Prediction System</h1>
    <h3>Machine Learning Powered Loan Approval Dashboard</h3>
    <p>✦ Machine Learning Project ✦</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📊 Project Overview")

    st.markdown("""
    ### Model Used

    - Logistic Regression

    ### Objective

    Predict whether a loan application
    is likely to be approved or rejected.

    ### Features

    - Loan approval prediction
    - Applicant information analysis
    - Machine learning decision support
    """)

    st.divider()

    st.info(
        "Built with Streamlit, Python and Scikit-Learn."
    )

# ==========================================
# APPLICANT INFORMATION
# ==========================================

st.subheader("Applicant Information")

col1, col2, col3 = st.columns(3)

with col1:
    Gender = st.selectbox(
        "Gender", ["Male", "Female"]
    )

    Married = st.selectbox(
        "Married", ["Yes", "No"]
    )

    Dependents = st.selectbox(
        "Number of Dependents", ["0", "1", "2", "3+"]
    )

    Education = st.selectbox(
        "Education", ["Graduate", "Not Graduate"]
    )

with col2:
    Self_Employed = st.selectbox(
        "Self Employed", ["Yes", "No"]
    )

    ApplicantIncome = st.number_input(
        "Applicant Income", min_value=0, value=5000
    )

    CoapplicantIncome = st.number_input(
        "Coapplicant Income", min_value=0, value=0
    )

    LoanAmount = st.number_input(
        "Loan Amount", min_value=1, value=150
    )

with col3:
    Loan_Amount_Term = st.number_input(
        "Loan Amount Term (Months)", min_value=1, value=360
    )

    Credit_History = st.selectbox(
        "Credit History", [1.0, 0.0]
    )

    Property_Area = st.selectbox(
        "Property Area", ["Urban", "Semiurban", "Rural"]
    )

# ==========================================
# LOAN APPROVAL PREDICTION
# ==========================================

if st.button("🔍 Predict Loan Approval"):

    input_data = pd.DataFrame([{
        "Gender": Gender,
        "Married": Married,
        "Dependents": Dependents,
        "Education": Education,
        "Self_Employed": Self_Employed,
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area": Property_Area
    }])

    input_data = pd.get_dummies(
        input_data, drop_first=True
    )

    input_data = input_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == "Y":
        st.success(
            "Congratulations! Your loan is predicted to be APPROVED."
        )
    else:
        st.error(
            "Your loan is predicted to be REJECTED."
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Loan Approval Prediction System | Machine Learning Project"
)
