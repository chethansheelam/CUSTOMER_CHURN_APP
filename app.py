import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# --- 1. Load the TRAINED MODEL and the RAW DATA ---
try:
    model = joblib.load('churn_model.pkl')
    raw_data = pd.read_csv('Telco-Customer-Churn.csv')
except FileNotFoundError:
    st.error("Missing necessary files. Make sure 'churn_model.pkl' and 'Telco-Customer-Churn.csv' are in the same folder.")
    st.stop()

# --- 2. Data Processing Function (to guarantee consistency) ---
@st.cache_data
def preprocess_data(df_raw):
    df = df_raw.drop(['customerID'], axis=1)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])
    
    X = df.drop('Churn', axis=1, errors='ignore')
    X = pd.get_dummies(X, drop_first=True)
    
    final_feature_columns = X.columns.tolist()
    numerical_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    
    scaler = StandardScaler()
    scaler.fit(X[numerical_cols])
    
    return scaler, final_feature_columns

# Pre-process the raw data to get the correctly fitted scaler and column list
scaler, feature_columns = preprocess_data(raw_data)

# --- 3. The Streamlit App Interface ---
st.title('Customer Churn Prediction App')
st.write("This app predicts if a customer will churn based on their details.")
st.header("Enter Customer Details")

col1, col2, col3 = st.columns(3)
with col1:
    tenure = st.slider('Tenure (months)', 0, 72, 2)
    contract = st.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
with col2:
    monthly_charges = st.slider('Monthly Charges ($)', 18.0, 120.0, 100.5)
    internet_service = st.selectbox('Internet Service', ['Fiber optic', 'DSL', 'No'])
with col3:
    senior_citizen = st.radio('Senior Citizen', ['Yes', 'No'])
    online_security = st.selectbox('Online Security', ['No', 'Yes', 'No internet service'])

# --- 4. Prediction Logic ---
if st.button('Predict Churn'):
    
    input_df = pd.DataFrame([pd.Series(0, index=feature_columns)])

    input_df.loc[0, 'tenure'] = tenure
    input_df.loc[0, 'MonthlyCharges'] = monthly_charges
    input_df.loc[0, 'SeniorCitizen'] = 1 if senior_citizen == 'Yes' else 0
    
    if contract == 'One year':
        input_df.loc[0, 'Contract_One year'] = 1
    elif contract == 'Two year':
        input_df.loc[0, 'Contract_Two year'] = 1
        
    if internet_service == 'Fiber optic':
        input_df.loc[0, 'InternetService_Fiber optic'] = 1
    elif internet_service == 'No':
        input_df.loc[0, 'InternetService_No'] = 1
        
    if online_security == 'Yes':
        input_df.loc[0, 'OnlineSecurity_Yes'] = 1
    elif online_security == 'No internet service':
        input_df.loc[0, 'OnlineSecurity_No internet service'] = 1
        
    input_df.loc[0, 'TotalCharges'] = tenure * monthly_charges
    
    input_df[['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(input_df[['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']])
    
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]
    
    st.subheader('Prediction Result')
    if prediction == 0:
        st.error(f'This customer is likely to CHURN (Probability: {prediction_proba[0]:.2f})')
    else:
        st.success(f'This customer is likely to STAY (Probability: {prediction_proba[1]:.2f})')
