import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.utils import setup_logging, save_artifact, load_artifact

logger = setup_logging()

class DataPreprocessor:
    """
    Cleans raw student performance data, handles outliers using IQR boundaries,
    encodes categorical features, and scales numerical columns.
    """
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.scaler = None
        self.outlier_bounds = {}
        
        # Categorical mappings
        self.parental_education_map = {
            "High School": 0,
            "Bachelors": 1,
            "Masters": 2,
            "PhD": 3
        }
        self.binary_map = {"Yes": 1, "No": 0}
        self.gender_map = {"Male": 1, "Female": 0}
        self.pass_fail_map = {"Pass": 1, "Fail": 0}

    def simulate_sleep_hours(self, df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
        """
        Simulates Sleep_Hours based on Study_Hours_per_Week and Past_Exam_Scores
        to satisfy lifestyle feature visualization and modeling requirements.
        
        Args:
            df (pd.DataFrame): Dataframe to add Sleep_Hours to.
            seed (int): Random seed for reproducibility.
            
        Returns:
            pd.DataFrame: Dataframe with simulated Sleep_Hours.
        """
        df_copy = df.copy()
        if "Sleep_Hours" in df_copy.columns:
            return df_copy
            
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 0.8, size=len(df_copy))
        
        # Simulating slight negative correlation with Study_Hours and positive with Past_Exam_Scores
        sleep = 8.0 - 0.04 * df_copy['Study_Hours_per_Week'] + 0.005 * df_copy['Past_Exam_Scores'] + noise
        df_copy['Sleep_Hours'] = np.clip(sleep, 4.0, 10.0).round(1)
        
        logger.info("Simulated Sleep_Hours feature successfully (Mean: %.2f, Std: %.2f)", 
                    df_copy['Sleep_Hours'].mean(), df_copy['Sleep_Hours'].std())
        return df_copy

    def fit_outlier_bounds(self, train_df: pd.DataFrame, num_cols: list[str]) -> None:
        """
        Calculates outlier thresholds (IQR method) using training data.
        
        Args:
            train_df (pd.DataFrame): Training dataframe.
            num_cols (list[str]): Numerical columns to analyze.
        """
        self.outlier_bounds = {}
        for col in num_cols:
            if col in train_df.columns:
                q25 = train_df[col].quantile(0.25)
                q75 = train_df[col].quantile(0.75)
                iqr = q75 - q25
                lower_bound = q25 - 1.5 * iqr
                upper_bound = q75 + 1.5 * iqr
                self.outlier_bounds[col] = (lower_bound, upper_bound)
                logger.info("Outlier bounds for '%s': Lower=%.2f, Upper=%.2f", col, lower_bound, upper_bound)
                
        # Save outlier bounds for prediction time
        os.makedirs(self.models_dir, exist_ok=True)
        save_artifact(self.outlier_bounds, os.path.join(self.models_dir, "outlier_bounds.pkl"))

    def cap_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Caps outliers using the fitted bounds in training.
        
        Args:
            df (pd.DataFrame): Input dataframe.
            
        Returns:
            pd.DataFrame: Dataframe with capped outliers.
        """
        df_copy = df.copy()
        
        # Load bounds if not loaded or fitted
        if not self.outlier_bounds:
            bounds_path = os.path.join(self.models_dir, "outlier_bounds.pkl")
            if os.path.exists(bounds_path):
                self.outlier_bounds = load_artifact(bounds_path)
            else:
                logger.warning("Outlier bounds not found, skipping outlier capping.")
                return df_copy
                
        for col, (lower, upper) in self.outlier_bounds.items():
            if col in df_copy.columns:
                capped_count = ((df_copy[col] < lower) | (df_copy[col] > upper)).sum()
                if capped_count > 0:
                    logger.info("Capping %d outliers in column '%s'", capped_count, col)
                df_copy[col] = np.clip(df_copy[col], lower, upper)
                
        return df_copy

    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encodes categorical variables into numeric values.
        
        Args:
            df (pd.DataFrame): Dataframe with categorical features.
            
        Returns:
            pd.DataFrame: Encoded dataframe.
        """
        df_copy = df.copy()
        
        # Encode Parental Education Level (Ordinal)
        if "Parental_Education_Level" in df_copy.columns:
            df_copy["Parental_Education_Level"] = df_copy["Parental_Education_Level"].map(self.parental_education_map)
            
        # Encode binary columns
        binary_cols = ["Internet_Access_at_Home", "Extracurricular_Activities"]
        for col in binary_cols:
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].map(self.binary_map)
                
        # Encode Gender
        if "Gender" in df_copy.columns:
            df_copy["Gender"] = df_copy["Gender"].map(self.gender_map)
            
        # Encode Pass_Fail
        if "Pass_Fail" in df_copy.columns:
            df_copy["Pass_Fail"] = df_copy["Pass_Fail"].map(self.pass_fail_map)
            
        # Drop Student_ID if exists
        if "Student_ID" in df_copy.columns:
            df_copy = df_copy.drop(columns=["Student_ID"])
            
        logger.info("Encoded categorical variables successfully.")
        return df_copy

    def fit_scaler(self, train_df: pd.DataFrame, num_cols: list[str]) -> None:
        """
        Fits a StandardScaler on the training numerical features.
        
        Args:
            train_df (pd.DataFrame): Cleaned and engineered training dataframe.
            num_cols (list[str]): Numerical columns to scale.
        """
        self.scaler = StandardScaler()
        existing_cols = [col for col in num_cols if col in train_df.columns]
        self.scaler.fit(train_df[existing_cols])
        
        os.makedirs(self.models_dir, exist_ok=True)
        save_artifact(self.scaler, os.path.join(self.models_dir, "scaler.pkl"))
        logger.info("Fitted StandardScaler on columns: %s", existing_cols)

    def scale_data(self, df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
        """
        Scales numerical features using the fitted scaler.
        
        Args:
            df (pd.DataFrame): Cleaned, engineered, and encoded dataframe.
            num_cols (list[str]): Numerical columns to scale.
            
        Returns:
            pd.DataFrame: Scaled dataframe.
        """
        df_copy = df.copy()
        
        if self.scaler is None:
            scaler_path = os.path.join(self.models_dir, "scaler.pkl")
            if os.path.exists(scaler_path):
                self.scaler = load_artifact(scaler_path)
            else:
                logger.warning("Scaler not found, skipping scaling.")
                return df_copy
                
        existing_cols = [col for col in num_cols if col in df_copy.columns]
        df_copy[existing_cols] = self.scaler.transform(df_copy[existing_cols])
        logger.info("Scaled numerical columns: %s", existing_cols)
        return df_copy
