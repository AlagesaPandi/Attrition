import streamlit as st
import os
import sys

# Define absolute directories relative to this script's path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Import our custom prediction helper (which triggers auto-load and auto-training)
from utils import predict_attrition

# Set streamlit page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS styling to make the interface look neat and modern
st.markdown("""
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 5px;
    }
    .subtitle {
        font-size: 16px;
        color: #4B5563;
        text-align: center;
        margin-bottom: 25px;
    }
    .results-card {
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #E5E7EB;
        background-color: #F9FAFB;
        margin-top: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# 1. Sidebar with project details
st.sidebar.header("💼 Project Information")
st.sidebar.markdown("""
**Title:**  
Employee Attrition Prediction Using Machine Learning

**Course / Branch:**  
B.Tech Information Technology

**Dataset:**  
IBM HR Analytics Dataset

**Model Used:**  
Random Forest Classifier
""")

# 2. Main Title and Subtitle
st.markdown('<div class="main-title">Employee Attrition Prediction App</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter employee parameters below to predict their attrition likelihood</div>', unsafe_allow_html=True)

# Check if the trained model files exist. If not, trigger auto-training with a spinner
models_exist = (
    os.path.exists(os.path.join(MODELS_DIR, "model.pkl")) and 
    os.path.exists(os.path.join(MODELS_DIR, "label_encoders.pkl")) and
    os.path.exists(os.path.join(MODELS_DIR, "feature_columns.pkl"))
)

if not models_exist:
    with st.spinner("🔄 Model files not found. Automatically training the Random Forest Classifier on the IBM HR Attrition dataset..."):
        try:
            import train
            train.main()
            models_exist = True
            st.success("🎉 Model trained and saved successfully on the fly!")
        except Exception as e:
            st.error(f"⚠️ Automatic model training failed: {e}")
            st.info("Please ensure that you have write permissions to this directory and requirements.txt libraries are installed.")

# Only display the input form if the model successfully exists or was trained
if models_exist:
    # 3. Form input fields
    with st.form("attrition_form"):
        st.subheader("📋 Input Employee Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider(
                "Age", 
                min_value=18, 
                max_value=60, 
                value=35,
                help="Age of the employee in years."
            )
            
            monthly_income = st.number_input(
                "Monthly Income ($)", 
                min_value=1000, 
                max_value=20000, 
                value=5000, 
                step=100,
                help="Monthly gross income in USD."
            )
            
            years_at_company = st.slider(
                "Years At Company", 
                min_value=0, 
                max_value=40, 
                value=5,
                help="Number of years the employee has spent at this company."
            )

        with col2:
            job_satisfaction = st.selectbox(
                "Job Satisfaction Level",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "1 - Low",
                    2: "2 - Medium",
                    3: "3 - High",
                    4: "4 - Very High"
                }[x],
                index=2,
                help="Employee's self-reported job satisfaction rating."
            )
            
            overtime = st.radio(
                "OverTime Work",
                options=["No", "Yes"],
                index=0,
                horizontal=True,
                help="Does the employee work overtime hours?"
            )
            
        predict_clicked = st.form_submit_button("Predict Attrition", use_container_width=True)

    # 5. Handle Prediction Click
    if predict_clicked:
        try:
            # Perform prediction
            prediction, probability_leave = predict_attrition(
                age=age,
                monthly_income=monthly_income,
                job_satisfaction=job_satisfaction,
                overtime=overtime,
                years_at_company=years_at_company
            )
            
            st.markdown("---")
            st.subheader("📊 Model Output & Analysis")
            
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                if prediction == "Yes":
                    st.warning("⚠️ **Employee Likely to Leave**")
                    st.markdown("""
                    **Analysis:**
                    The model predicts that this employee is at high risk of leaving the company. 
                    
                    **Retention Recommendations:**
                    * Consider offering career growth opportunities.
                    * Reduce overtime pressure or offer compensatory rest.
                    * Review job satisfaction drivers.
                    """)
                else:
                    st.success("✅ **Employee Likely to Stay**")
                    st.markdown("""
                    **Analysis:**
                    The model predicts that this employee is likely to remain at the company.
                    
                    **Retention Recommendations:**
                    * Continue maintaining the current positive workspace conditions.
                    * Conduct regular feedback syncs to keep satisfaction high.
                    """)
            
            with res_col2:
                st.markdown("<div class='results-card'>", unsafe_allow_html=True)
                st.write("**Prediction Probability Breakdown:**")
                
                st.write(f"Probability of Attrition (Leaving): **{probability_leave * 100:.2f}%**")
                st.progress(probability_leave)
                
                probability_stay = 1.0 - probability_leave
                st.write(f"Probability of Retention (Staying): **{probability_stay * 100:.2f}%**")
                st.progress(probability_stay)
                st.markdown("</div>", unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.info("Please make sure all model assets are correctly placed in the 'models' directory.")