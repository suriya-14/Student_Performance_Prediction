import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.predict import predict_score

# --- Page Configuration ---
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Premium CSS Styling ---
st.markdown("""
    <style>
    /* Main Layout Styling */
    .reportview-container {
        background: #f8f9fa;
    }
    
    /* Header Card */
    .header-card {
        background: linear-gradient(135deg, #1f4068, #162447);
        color: white;
        padding: 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .header-card h1 {
        font-weight: 700;
        margin-bottom: 0.5rem;
        color: #ffffff !important;
        font-size: 2.5rem;
    }
    .header-card p {
        font-size: 1.1rem;
        opacity: 0.9;
        margin: 0;
    }
    
    /* Info Card */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        border-left: 6px solid #1f4068;
        margin-bottom: 1.5rem;
    }
    .metric-card-pass {
        border-left-color: #2ec4b6;
    }
    .metric-card-fail {
        border-left-color: #e63946;
    }
    .metric-card h3 {
        margin: 0 0 0.5rem 0;
        font-size: 1rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card .value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #222831;
    }
    .metric-card .status-pass {
        color: #2ec4b6;
    }
    .metric-card .status-fail {
        color: #e63946;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
    <div class="header-card">
        <h1>🎓 Student Exam Performance Predictor</h1>
        <p>An end-to-end Machine Learning system predicting student success using demographic, academic, and lifestyle analytics.</p>
    </div>
""", unsafe_allow_html=True)

# --- Sidebar Inputs ---
st.sidebar.header("📝 Student Attributes")
st.sidebar.write("Configure student details below:")

gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
parent_edu = st.sidebar.selectbox("Parental Education Level", ["High School", "Bachelors", "Masters", "PhD"])
internet = st.sidebar.selectbox("Internet Access at Home", ["Yes", "No"])
extracurricular = st.sidebar.selectbox("Extracurricular Activities", ["Yes", "No"])

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Academic Metrics")
study_hours = st.sidebar.slider("Weekly Study Hours", min_value=10, max_value=39, value=25, step=1)
attendance = st.sidebar.slider("Attendance Rate (%)", min_value=50.0, max_value=100.0, value=85.0, step=0.5)
past_scores = st.sidebar.slider("Past Exam Score (50-100)", min_value=50, max_value=100, value=75, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("💤 Lifestyle Metrics")
auto_sleep = st.sidebar.checkbox("Simulate Sleep Hours", value=True, help="Simulate sleep hours based on study habits")
if auto_sleep:
    sleep_hours = None
    st.sidebar.info("Sleep hours will be simulated using predictive guidelines.")
else:
    sleep_hours = st.sidebar.slider("Average Sleep Hours", min_value=4.0, max_value=10.0, value=7.0, step=0.1)

# --- Check Model Availability ---
model_path = os.path.join("models", "best_model.pkl")
model_exists = os.path.exists(model_path)

if not model_exists:
    st.warning("⚠️ Prediction model is currently being trained or not found. Please run the model training script `python main.py` first.")
else:
    # --- Prediction Trigger ---
    st.markdown("### 🎯 Score Analysis")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("Click below to run prediction using the best trained model:")
        predict_button = st.button("🔮 Predict Exam Score", use_container_width=True)
        
        # We also trigger automatically for a fluid interactive experience
        # But we'll run prediction either way
        student_dict = {
            "Student_ID": "STREAMLIT_APP",
            "Gender": gender,
            "Study_Hours_per_Week": study_hours,
            "Attendance_Rate": attendance,
            "Past_Exam_Scores": past_scores,
            "Parental_Education_Level": parent_edu,
            "Internet_Access_at_Home": internet,
            "Extracurricular_Activities": extracurricular,
            "Sleep_Hours": sleep_hours
        }
        
        try:
            # Predict
            score, status, sleep_h = predict_score(student_dict)
            
            # Determine card style
            status_style = "metric-card-pass" if status == "Pass" else "metric-card-fail"
            status_class = "status-pass" if status == "Pass" else "status-fail"
            
            st.markdown(f"""
                <div class="metric-card">
                    <h3>Predicted Exam Score</h3>
                    <div class="value">{score:.2f} <span style="font-size: 1.2rem; color: #888;">/ 100</span></div>
                </div>
                <div class="metric-card {status_style}">
                    <h3>Academic Outcome</h3>
                    <div class="value {status_class}">{status.upper()}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Confidence message
            if status == "Pass":
                st.success("🎉 **Confidence Message**: The student is highly likely to pass the final exam. Keep up the attendance and study habits!")
            else:
                st.error("⚠️ **Confidence Message**: The student is at risk of failing the exam. Early interventions, such as improving attendance and scheduling extra tutoring, are highly recommended.")
                
        except Exception as e:
            st.error(f"Error executing prediction: {e}")
            
    with col2:
        st.write("📊 **Student Standing relative to historical distribution**")
        
        # Load training/raw data to plot distribution
        try:
            raw_data_path = os.path.join("data", "raw", "student_performance_dataset.csv")
            if os.path.exists(raw_data_path):
                # Load a unique copy of final scores
                df_raw = pd.read_csv(raw_data_path).drop_duplicates()
                
                fig, ax = plt.subplots(figsize=(8, 4.5))
                sns.kdeplot(df_raw["Final_Exam_Score"], fill=True, color="#1f4068", ax=ax, label="Historical Score Distribution")
                ax.axvline(score, color="red", linestyle="--", linewidth=2.5, label=f"Predicted Score: {score:.1f}")
                
                ax.set_title("Predicted Score vs Historical Students", fontsize=12, fontweight='bold')
                ax.set_xlabel("Final Exam Score")
                ax.set_ylabel("Student Density")
                ax.legend(loc="upper left")
                ax.set_xlim(45, 85)
                
                st.pyplot(fig)
                plt.close()
            else:
                st.info("Historical data distribution chart unavailable (raw data file not found).")
        except Exception as e:
            st.info(f"Historical distribution chart could not be loaded: {e}")

# --- Footer Info ---
st.markdown("---")
st.markdown("<p style='text-align: center; color: #888; font-size: 0.9rem;'>🎓 Student Performance Prediction System | Industry-grade Portfolio Project</p>", unsafe_allow_html=True)
