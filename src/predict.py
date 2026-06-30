import os
import argparse
import pandas as pd
import numpy as np
import joblib
from src.utils import setup_logging

logger = setup_logging("predict.log")

def get_arg_parser() -> argparse.ArgumentParser:
    """Configures CLI argument parser for student attributes."""
    parser = argparse.ArgumentParser(
        description="Predict a student's final exam score using demographic, academic, and lifestyle parameters."
    )
    # Required arguments
    parser.add_argument("--gender", type=str, required=True, choices=["Male", "Female"], help="Student Gender")
    parser.add_argument("--study_hours", type=int, required=True, help="Weekly Study Hours (10 to 39)")
    parser.add_argument("--attendance", type=float, required=True, help="Attendance Rate %% (50 to 100)")
    parser.add_argument("--past_scores", type=int, required=True, help="Past Exam Score (50 to 100)")
    parser.add_argument("--parent_edu", type=str, required=True, 
                        choices=["High School", "Bachelors", "Masters", "PhD"], 
                        help="Parental Education Level")
    parser.add_argument("--internet", type=str, required=True, choices=["Yes", "No"], help="Internet Access at Home")
    parser.add_argument("--extracurricular", type=str, required=True, choices=["Yes", "No"], 
                        help="Participation in Extracurricular Activities")
    
    # Optional arguments
    parser.add_argument("--sleep_hours", type=float, default=None, 
                        help="Average sleep hours per night. If omitted, will be simulated based on study hours and past scores.")
    return parser

def predict_score(input_data: dict) -> tuple[float, str]:
    """
    Loads prediction pack, preprocesses the input dictionary, and predicts final score.
    
    Args:
        input_data (dict): Student parameters.
        
    Returns:
        tuple[float, str]: Predicted Final Exam Score, and Pass/Fail status.
    """
    model_pack_path = os.path.join("models", "best_model.pkl")
    if not os.path.exists(model_pack_path):
        raise FileNotFoundError(f"Model package not found at '{model_pack_path}'. Run training first.")
        
    # Load package
    pack = joblib.load(model_pack_path)
    model = pack["model"]
    scaler = pack["scaler"]
    outlier_bounds = pack["outlier_bounds"]
    fe_params = pack["feature_engineering_params"]
    feature_names = pack["feature_names"]
    
    # 1. Create DataFrame
    df = pd.DataFrame([input_data])
    
    # 2. Simulate Sleep_Hours if not provided
    if df["Sleep_Hours"].iloc[0] is None:
        # Use same linear simulation equation as training
        # 8.0 - 0.04 * study_hours + 0.005 * past_scores
        study_h = df["Study_Hours_per_Week"].iloc[0]
        past_s = df["Past_Exam_Scores"].iloc[0]
        simulated_sleep = 8.0 - 0.04 * study_h + 0.005 * past_s
        df["Sleep_Hours"] = np.clip(simulated_sleep, 4.0, 10.0).round(1)
        logger.info("Simulated Sleep_Hours for input student: %.1f", df["Sleep_Hours"].iloc[0])
        
    # 3. Cap Outliers using fitted bounds
    for col, (lower, upper) in outlier_bounds.items():
        if col in df.columns:
            df[col] = np.clip(df[col], lower, upper)
            
    # 4. Feature Engineering
    # Study Efficiency
    df["Study_Efficiency"] = df["Past_Exam_Scores"] / (df["Study_Hours_per_Week"] + 1)
    
    # Attendance Category
    rate = df["Attendance_Rate"].iloc[0]
    if rate < 60.0:
        attend_cat = 'Critical'
    elif rate < 75.0:
        attend_cat = 'Poor'
    elif rate < 90.0:
        attend_cat = 'Good'
    else:
        attend_cat = 'Excellent'
    attend_map = {'Critical': 0, 'Poor': 1, 'Good': 2, 'Excellent': 3}
    df["Attendance_Category"] = attend_map[attend_cat]
    
    # Study-to-Attendance Ratio
    df["Study_to_Attendance_Ratio"] = df["Study_Hours_per_Week"] / (df["Attendance_Rate"] + 1e-5)
    
    # Performance Trend
    edu_level = df["Parental_Education_Level"].iloc[0]
    global_mean = fe_params.get("global_past_exam_mean", 78.0)
    edu_means = fe_params.get("parental_edu_perf_mean", {})
    edu_mean = edu_means.get(edu_level, global_mean)
    df["Performance_Trend"] = df["Past_Exam_Scores"] - edu_mean
    
    # Consistency Score
    norm_study = (df["Study_Hours_per_Week"].iloc[0] - 10.0) / 29.0
    norm_attend = (df["Attendance_Rate"].iloc[0] - 50.0) / 50.0
    df["Consistency_Score"] = (norm_study + norm_attend) / 2.0
    
    # Academic Engagement Score
    extra_val = 1 if df["Extracurricular_Activities"].iloc[0] == "Yes" else 0
    df["Academic_Engagement_Score"] = (df["Attendance_Rate"] * 0.4) + (df["Study_Hours_per_Week"] * 0.4) + (extra_val * 20)
    
    # Previous Grade Category
    past_score = df["Past_Exam_Scores"].iloc[0]
    if past_score >= 90.0:
        grade_cat = 'A'
    elif past_score >= 80.0:
        grade_cat = 'B'
    elif past_score >= 70.0:
        grade_cat = 'C'
    elif past_score >= 60.0:
        grade_cat = 'D'
    else:
        grade_cat = 'F'
    grade_map = {'F': 0, 'D': 1, 'C': 2, 'B': 3, 'A': 4}
    df["Previous_Grade_Category"] = grade_map[grade_cat]
    
    # Weekly Study Index
    df["Weekly_Study_Index"] = df["Study_Hours_per_Week"] * (df["Attendance_Rate"] / 100.0)
    
    # 5. Encode Categorical variables into numeric
    parental_education_map = {"High School": 0, "Bachelors": 1, "Masters": 2, "PhD": 3}
    binary_map = {"Yes": 1, "No": 0}
    gender_map = {"Male": 1, "Female": 0}
    
    df["Parental_Education_Level"] = df["Parental_Education_Level"].map(parental_education_map)
    df["Internet_Access_at_Home"] = df["Internet_Access_at_Home"].map(binary_map)
    df["Extracurricular_Activities"] = df["Extracurricular_Activities"].map(binary_map)
    df["Gender"] = df["Gender"].map(gender_map)
    
    # Drop Student_ID if exists
    if "Student_ID" in df.columns:
        df = df.drop(columns=["Student_ID"])
        
    # Cache unscaled sleep hours to return for logging/printing
    unscaled_sleep = float(df["Sleep_Hours"].iloc[0])
    
    # 6. Scale numerical columns
    scaled_cols = [
        "Study_Hours_per_Week", "Attendance_Rate", "Past_Exam_Scores", "Sleep_Hours",
        "Study_Efficiency", "Study_to_Attendance_Ratio", "Performance_Trend",
        "Consistency_Score", "Academic_Engagement_Score", "Weekly_Study_Index"
    ]
    df[scaled_cols] = scaler.transform(df[scaled_cols])
    
    # 7. Reorder columns to match feature_names
    df = df[feature_names]
    
    # 8. Predict score
    predicted_score = float(model.predict(df)[0])
    
    # Threshold for Pass/Fail is 60.0
    status = "Pass" if predicted_score >= 60.0 else "Fail"
    
    return predicted_score, status, unscaled_sleep

if __name__ == "__main__":
    parser = get_arg_parser()
    args = parser.parse_args()
    
    # Convert CLI args to dictionary matching dataset headers
    student_dict = {
        "Student_ID": "CLI_QUERY",
        "Gender": args.gender,
        "Study_Hours_per_Week": args.study_hours,
        "Attendance_Rate": args.attendance,
        "Past_Exam_Scores": args.past_scores,
        "Parental_Education_Level": args.parent_edu,
        "Internet_Access_at_Home": args.internet,
        "Extracurricular_Activities": args.extracurricular,
        "Sleep_Hours": args.sleep_hours
    }
    
    try:
        score, status, sleep_h = predict_score(student_dict)
        print("\n" + "=" * 50)
        print("STUDENT PERFORMANCE PREDICTION RESULT")
        print("=" * 50)
        print(f"Input Attributes:")
        for k, v in student_dict.items():
            if k != "Student_ID" and k != "Sleep_Hours" and v is not None:
                print(f" - {k.replace('_', ' ').title()}: {v}")
        print(f" - Sleep Hours: {sleep_h:.1f}" + (" (Simulated)" if args.sleep_hours is None else ""))
        print("-" * 50)
        print(f"Predicted Final Exam Score: {score:.2f} / 100")
        print(f"Predicted Result Status:    {status.upper()}")
        print("=" * 50 + "\n")
    except Exception as e:
        print(f"Error during prediction: {e}")
        logger.error("Error during prediction: %s", str(e), exc_info=True)
