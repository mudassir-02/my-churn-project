import streamlit as st
import pandas as pd
import joblib

# --- 1. SETUP & MODEL LOADING ---
try:
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
except:
    st.error("Error: Model files not found. Please run 'python train_model.py' first.")
    st.stop()

st.title("Customer Churn Prediction Demo")
st.write("Enter customer details to see churn risk (Idea #36)")

# --- 2. INPUT FORM (Aapka Purana Code) ---
with st.form("churn_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 10.0, 150.0, 70.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 9000.0, 800.0)
    
    with col2:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    submitted = st.form_submit_button("Predict Churn Risk")

# --- 3. PREDICTION LOGIC (Aapka Purana Code) ---
if submitted:
    input_data = {
        'tenure': tenure,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'Contract_One year': 1 if contract == "One year" else 0,
        'Contract_Two year': 1 if contract == "Two year" else 0,
        'InternetService_Fiber optic': 1 if internet_service == "Fiber optic" else 0,
        'InternetService_No': 1 if internet_service == "No" else 0,
        'PaymentMethod_Credit card (automatic)': 1 if payment_method == "Credit card (automatic)" else 0,
        'PaymentMethod_Electronic check': 1 if payment_method == "Electronic check" else 0,
        'PaymentMethod_Mailed check': 1 if payment_method == "Mailed check" else 0,
        'PaperlessBilling_Yes': 1 if paperless_billing == "Yes" else 0,
        'TechSupport_No internet service': 1 if tech_support == "No internet service" else 0,
        'TechSupport_Yes': 1 if tech_support == "Yes" else 0,
    }

    df_input = pd.DataFrame([input_data])
    df_input = df_input.reindex(columns=feature_names, fill_value=0)
    scaled_input = scaler.transform(df_input)
    
    prob = model.predict_proba(scaled_input)[0][1]
    risk = round(prob * 100, 1)
    
    st.subheader("Result")
    st.metric("Churn Risk", f"{risk}%")
    
    if prob > 0.5:
        st.error("**High Risk** – This customer is likely to churn soon.")
    else:
        st.success("**Low Risk** – Customer likely to stay.")

st.info("This is a simple demo using Random Forest on Telco Churn dataset. Accuracy ~80%.")

# --- 4. NEW ADDITION: VIEW CHURN DATA ---
st.divider()  # Line kheench di
st.subheader("📋 Customers Who Left (Churn Data)")

# Checkbox banaya taake screen clutter na ho
if st.checkbox("Show List of Churned Customers"):
    try:
        # NOTE: Agar file ka naam alag hai, toh yahan change karein
        # Example: 'churn.csv' ya 'data/churn.csv'
        df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv') 
        
        # Sirf wo log filter karein jo chod gaye (Churn='Yes')
        churn_customers = df[df['Churn'] == 'Yes']
        
        # Count dikhayein
        st.warning(f"Total {len(churn_customers)} customers found who left the company.")
        
        # Table show karein
        st.dataframe(churn_customers)
        
    except FileNotFoundError:
        st.error("⚠️ File nahi mili! Check karein ke 'data' folder mein CSV file mojood hai aur naam sahi hai.")
    except Exception as e:
        st.error(f"⚠️ Error: {e}")