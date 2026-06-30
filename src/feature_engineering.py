import os
import pandas as pd
import numpy as np
from src.utils import setup_logging, save_artifact, load_artifact

logger = setup_logging()

class FeatureEngineer:
    """
    Constructs meaningful predictive features from student demographics,
    academics, and lifestyle records. Fits parameters on training data 
    and applies them to test/unseen data to prevent data leakage.
    """
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.parental_edu_perf_mean = {}
        self.global_past_exam_mean = 78.0 # Default fallback
        
        # Category mappings
        self.attendance_cat_map = {'Critical': 0, 'Poor': 1, 'Good': 2, 'Excellent': 3}
        self.grade_cat_map = {'F': 0, 'D': 1, 'C': 2, 'B': 3, 'A': 4}

    def fit(self, train_df: pd.DataFrame) -> None:
        """
        Learns statistical mappings (e.g. mean past exam score per parental education level)
        from the training dataset.
        
        Args:
            train_df (pd.DataFrame): Training dataframe.
        """
        logger.info("Fitting FeatureEngineer parameters on training data...")
        
        # Global mean for fallback
        if "Past_Exam_Scores" in train_df.columns:
            self.global_past_exam_mean = float(train_df["Past_Exam_Scores"].mean())
            
        # Group mean of Past_Exam_Scores by Parental_Education_Level
        if "Parental_Education_Level" in train_df.columns and "Past_Exam_Scores" in train_df.columns:
            # Group by raw education category (object)
            grouped = train_df.groupby("Parental_Education_Level")["Past_Exam_Scores"].mean()
            self.parental_edu_perf_mean = grouped.to_dict()
            logger.info("Parental Education level past exam means: %s", self.parental_edu_perf_mean)
            
        # Save fitted params
        os.makedirs(self.models_dir, exist_ok=True)
        params = {
            "global_past_exam_mean": self.global_past_exam_mean,
            "parental_edu_perf_mean": self.parental_edu_perf_mean
        }
        save_artifact(params, os.path.join(self.models_dir, "feature_engineering_params.pkl"))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates engineered features for the dataframe.
        
        Args:
            df (pd.DataFrame): Raw or preprocessed dataframe.
            
        Returns:
            pd.DataFrame: Dataframe with 8 new engineered features.
        """
        df_copy = df.copy()
        
        # Load parameters if not fitted
        if not self.parental_edu_perf_mean:
            params_path = os.path.join(self.models_dir, "feature_engineering_params.pkl")
            if os.path.exists(params_path):
                params = load_artifact(params_path)
                self.global_past_exam_mean = params["global_past_exam_mean"]
                self.parental_edu_perf_mean = params["parental_edu_perf_mean"]
            else:
                logger.warning("Fitted feature engineering parameters not found. Using defaults.")
                
        logger.info("Creating 8 engineered features...")
        
        # 1. Study Efficiency = Past_Exam_Scores / (Study_Hours_per_Week + 1)
        df_copy["Study_Efficiency"] = df_copy["Past_Exam_Scores"] / (df_copy["Study_Hours_per_Week"] + 1)
        
        # 2. Attendance Category
        # Critical (< 60), Poor (60-75), Good (75-90), Excellent (>= 90)
        def get_attendance_cat(rate):
            if rate < 60.0:
                return 'Critical'
            elif rate < 75.0:
                return 'Poor'
            elif rate < 90.0:
                return 'Good'
            else:
                return 'Excellent'
        
        attendance_cats = df_copy["Attendance_Rate"].apply(get_attendance_cat)
        df_copy["Attendance_Category"] = attendance_cats.map(self.attendance_cat_map)
        
        # 3. Study-to-Attendance Ratio
        df_copy["Study_to_Attendance_Ratio"] = df_copy["Study_Hours_per_Week"] / (df_copy["Attendance_Rate"] + 1e-5)
        
        # 4. Performance Trend = Past_Exam_Scores - Mean_Past_Exam_Scores_for_same_Parental_Education_Level
        # Map using fitted group means
        edu_means = df_copy["Parental_Education_Level"].map(self.parental_edu_perf_mean).fillna(self.global_past_exam_mean)
        df_copy["Performance_Trend"] = df_copy["Past_Exam_Scores"] - edu_means
        
        # 5. Consistency Score = (Normalized_Study_Hours + Normalized_Attendance) / 2
        # Normalization using domain bounds (Study Hours: 10 to 39, Attendance: 50 to 100)
        norm_study = (df_copy["Study_Hours_per_Week"] - 10.0) / 29.0
        norm_attend = (df_copy["Attendance_Rate"] - 50.0) / 50.0
        df_copy["Consistency_Score"] = (norm_study + norm_attend) / 2.0
        
        # 6. Academic Engagement Score = (Attendance_Rate * 0.4) + (Study_Hours_per_Week * 0.4) + (Extracurricular_Activities_Yes * 20)
        # Check if Extracurriculars is string Yes/No or already mapped to 0/1
        extra_encoded = df_copy["Extracurricular_Activities"].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).fillna(0)
        df_copy["Academic_Engagement_Score"] = (df_copy["Attendance_Rate"] * 0.4) + (df_copy["Study_Hours_per_Week"] * 0.4) + (extra_encoded * 20)
        
        # 7. Previous Grade Category
        # A (>= 90), B (80-89), C (70-79), D (60-69), F (< 60)
        def get_grade_cat(score):
            if score >= 90.0:
                return 'A'
            elif score >= 80.0:
                return 'B'
            elif score >= 70.0:
                return 'C'
            elif score >= 60.0:
                return 'D'
            else:
                return 'F'
                
        grade_cats = df_copy["Past_Exam_Scores"].apply(get_grade_cat)
        df_copy["Previous_Grade_Category"] = grade_cats.map(self.grade_cat_map)
        
        # 8. Weekly Study Index = Study_Hours_per_Week * (Attendance_Rate / 100)
        df_copy["Weekly_Study_Index"] = df_copy["Study_Hours_per_Week"] * (df_copy["Attendance_Rate"] / 100.0)
        
        logger.info("Engineered features created. Data shape is now: %s", df_copy.shape)
        return df_copy
