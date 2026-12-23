# Loan Prediction System

## Project Overview
The Loan Prediction System is a Machine Learning application
that predicts whether a loan application is likely to be
approved or rejected.

The project uses Logistic Regression, the best-performing
model selected after comparing three classification algorithms.

## Problem Statement
Financial institutions receive many loan applications.
This project uses Machine Learning to support loan assessment
by predicting potential loan approval outcomes.

## Project Objectives
- Develop a loan prediction model.
- Clean and preprocess loan application data.
- Train and evaluate classification algorithms.
- Select the best-performing model.
- Build an interactive Streamlit application.

## Dataset
The dataset contains applicant information.

Main features:
- Gender
- Married
- Dependents
- Education
- Self_Employed
- ApplicantIncome
- CoapplicantIncome
- LoanAmount
- Loan_Amount_Term
- Credit_History
- Property_Area

Target variable: Loan_Status
- Y = Loan Approved
- N = Loan Rejected

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Google Colab

## Machine Learning Models
Three classification algorithms were explored:
1. Logistic Regression
2. Random Forest
3. XGBoost

Best Model: Logistic Regression

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score

## Application Features
- Enter applicant information.
- Predict loan approval outcomes.
- Display prediction results.
- Simple and interactive interface.

## Project Files
- app.py: Streamlit application
- loan_prediction_model.pkl: Trained model
- loan_scaler.pkl: Feature scaler
- model_columns.pkl: Model input columns
- requirements.txt: Project dependencies
- README.md: Project documentation

## How to Run the Application

Install the required packages:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## Deployment
The application is prepared for deployment using
Streamlit Community Cloud.

## Limitations
- Predictions depend on the quality of the dataset.
- Predictions do not guarantee actual loan approval.
- The model should not replace responsible human review.
- Fairness and potential bias must be considered.

## Conclusion
The Loan Prediction System demonstrates how Machine
Learning can be used to predict loan approval outcomes.

The project provides practical experience in data
preprocessing, model training, evaluation, and
Streamlit application development.

## Project Information
- Project: Loan Prediction System
- Best Model: Logistic Regression
- Language: Python
- Environment: Google Colab
- Framework: Streamlit

Disclaimer: This project is developed for educational
purposes and should not be used as the sole basis for
real-world lending decisions.
