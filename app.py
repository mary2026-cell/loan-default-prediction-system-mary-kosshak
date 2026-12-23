app_py_content = """
import streamlit as st
import joblib
import pandas as pd

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="💳",
    layout="wide"
)

# LOAD TRAINED MODEL AND PREPROCESSING FILES

model = joblib.load("loan_prediction_model.pkl")

scaler = joblib.load("loan_scaler.pkl")

model_columns = joblib.load("model_columns.pkl")
# CUSTOM CSS

st.markdown('''

''', unsafe_allow_html=True)

# SIDEBAR

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/3135/3135715.png",
        width=150
    )

    st.title("📊 Project Overview")

    st.markdown('''
    ### Models Used

    - Logistic Regression
    - Random Forest
    - XGBoost


   ### Objective

Predict whether a loan application is likely to be approved or rejected.

   ### Features

- Loan approval prediction
- Applicant information analysis
- Machine learning decision support
    st.divider()

    st.info(
        "Built with Streamlit, Scikit-Learn and XGBoost."
    )

# HEADER

st.markdown(
    "💳 Loan Default Prediction System",
    unsafe_allow_html=True
)

st.markdown(
    "Machine Learning Powered Credit Risk Assessment Dashboard",
    unsafe_allow_html=True
)
st.markdown(
    "Machine Learning Powered Credit Risk Assessment Dashboard",
    unsafe_allow_html=True
)

st.divider()

# INPUT SECTION

st.subheader("Applicant Information")

col1, col2, col3 = st.columns(3)

with col1:
    Gender = st.selectbox("Gender", ["Male", "Female"])
    Married = st.selectbox("Married", ["Yes", "No"])
    Dependents = st.selectbox(
        "Number of Dependents",
        ["0", "1", "2", "3+"]
    )
    Education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

with col2:
    Self_Employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )
    ApplicantIncome = st.number_input(
        "Applicant Income",
        min_value=0,
        value=5000
    )
    CoapplicantIncome = st.number_input(
        "Coapplicant Income",
        min_value=0,
        value=0
    )
    LoanAmount = st.number_input(
        "Loan Amount",
        min_value=1,
        value=150
    )

with col3:
    Loan_Amount_Term = st.number_input(
        "Loan Amount Term (Months)",
        min_value=1,
        value=360
    )
    Credit_History = st.selectbox(
        "Credit History",
        [1.0, 0.0]
    )
    Property_Area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

# PREDICTION

if st.button("Predict Loan Approval"):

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
        input_data,
        drop_first=True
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
        st.success("Congratulations! Your loan is predicted to be APPROVED.")
    else:
        st.error("Your loan is predicted to be REJECTED.")

if st.button("🔍 Predict Loan Risk"):

    # Create a dictionary for the input features
    input_dict = {
        'Age': [Age],
        'Income': [Income],
        'LoanAmount': [LoanAmount],
        'CreditScore': [CreditScore],
        'MonthsEmployed': [MonthsEmployed],
        'NumCreditLines': [NumCreditLines],
        'InterestRate': [InterestRate],
        'LoanTerm': [LoanTerm],
        'DTIRatio': [DTIRatio]
    }

    # Create a DataFrame from the input dictionary
    input_data_df = pd.DataFrame(input_dict)


    # Get the column names from the training data X
    # This list is obtained from the kernel state's 'X' variable.
    expected_columns = [
        'Age', 'Income', 'LoanAmount', 'CreditScore', 'MonthsEmployed',
        'NumCreditLines', 'InterestRate', 'LoanTerm', 'DTIRatio',
        'Education_High School', "Education_Master's", 'Education_PhD',
        'EmploymentType_Part-time', 'EmploymentType_Self-employed', 'EmploymentType_Un'
        'EmploymentType_Unemployed', 'MaritalStatus_Married', 'MaritalStatus_Single',
        'HasMortgage_Yes', 'HasDependents_Yes', 'LoanPurpose_Business',
        'LoanPurpose_Education', 'LoanPurpose_Home', 'LoanPurpose_Other',
        'HasCoSigner_Yes'
    ]

    # Create an empty DataFrame with all expected columns
    final_input_df = pd.DataFrame(columns=expected_columns)

    # Populate the known numeric features
    for col in input_data_df.columns:
        if col in final_input_df.columns:
            final_input_df[col] = input_data_df[col]

    # Fill all other columns (categorical one-hot encoded) with 0
    for col in final_input_df.columns:
        if col not in input_data_df.columns:
            final_input_df[col] = 0

    # Ensure the order of columns matches the training data 'X'
    final_input_df = final_input_df[expected_columns]

    prediction = model.predict(final_input_df)[0]

    probability = model.predict_proba(
        final_input_df
    )[0][1]

    st.divider()

    st.subheader("Prediction Result")

    colA, colB = st.columns(2)

    with colA:

        if prediction == 1:

            st.error(
                f'''
                ⚠️ HIGH DEFAULT RISK

                Probability of Default:
                {probability:.2%}
                '''
            )

        else:

            st.success(
                f'''
                ✅ LOW DEFAULT RISK

                Confidence:
                {(1-probability):.2%}
                '''
            )

    with colB:

        st.metric(
            "Default Probability",
            f"{probability:.2%}"
        )

        st.progress(float(probability))
    st.metric(
        "Risk Level",
        "High Risk" if prediction == 1 else "Low Risk"
    )

# FOOTER

st.divider()

st.caption(
    "Loan Approval Prediction System | Machine Learning Project"
)
"""

with open("app.py", "w") as f:
    f.write(app_py_content)

print("app.py has been created successfully!")
