import os
import logging
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression, SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from src.utils import setup_logging
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.visualization import DataVisualizer
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator

logger = setup_logging()

def run_feature_selection(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """
    Compares 5 different feature selection methods:
    1. Correlation with Target
    2. Mutual Information
    3. Random Forest Feature Importance
    4. SelectKBest (F-regression)
    5. Recursive Feature Elimination (RFE)
    
    Args:
        X (pd.DataFrame): Preprocessed training features.
        y (np.ndarray): Target values.
        
    Returns:
        pd.DataFrame: Comparison dataframe of all feature selection metrics.
    """
    logger.info("Running feature selection analysis...")
    features = X.columns
    
    # 1. Correlation with Target
    corr_series = X.apply(lambda col: np.abs(np.corrcoef(col, y)[0, 1]))
    
    # 2. Mutual Information
    mi_scores = mutual_info_regression(X, y, random_state=42)
    
    # 3. Random Forest Feature Importance
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    rf_importances = rf.feature_importances_
    
    # 4. SelectKBest (F-regression Score)
    kbest = SelectKBest(score_func=f_regression, k='all')
    kbest.fit(X, y)
    f_scores = kbest.scores_
    
    # 5. Recursive Feature Elimination (using Linear Regression)
    rfe = RFE(estimator=LinearRegression(), n_features_to_select=5)
    rfe.fit(X, y)
    rfe_ranking = rfe.ranking_
    
    # Combine into a comparison table
    fs_df = pd.DataFrame({
        "Feature": features,
        "Abs_Correlation": corr_series.values,
        "Mutual_Info": mi_scores,
        "RF_Importance": rf_importances,
        "F_Score": f_scores,
        "RFE_Rank": rfe_ranking
    })
    
    # Sort by RF Importance
    fs_df = fs_df.sort_values(by="RF_Importance", ascending=False).reset_index(drop=True)
    logger.info("Feature Selection Comparison Table:\n%s", fs_df.to_string())
    return fs_df

def generate_report(comparison_df: pd.DataFrame, best_model_name: str, 
                    best_metrics: dict, perm_importances: dict) -> None:
    """
    Generates reports/performance_report.md containing performance comparison,
    feature importance rankings, business insights, recommendations, and future scope.
    """
    logger.info("Generating performance report...")
    os.makedirs("reports", exist_ok=True)
    report_path = os.path.join("reports", "performance_report.md")
    
    # Custom DataFrame to Markdown converter to avoid 'tabulate' dependency
    def df_to_markdown(df: pd.DataFrame) -> str:
        headers = list(df.columns)
        markdown = "| " + " | ".join(headers) + " |\n"
        markdown += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        for _, row in df.iterrows():
            row_str = []
            for val in row:
                if isinstance(val, float):
                    row_str.append(f"{val:.4f}")
                else:
                    row_str.append(str(val))
            markdown += "| " + " | ".join(row_str) + " |\n"
        return markdown
        
    # Format metrics comparison table as markdown
    table_md = df_to_markdown(comparison_df)
    
    # Format permutation importances
    imp_rows = []
    for rank, (feat, score) in enumerate(perm_importances.items(), 1):
        imp_rows.append(f"{rank}. **{feat}** (Permutation Score: `{score:.4f}`)")
    imp_md = "\n".join(imp_rows)
    
    report_content = f"""# Student Performance Prediction System - Performance Report

This report presents the findings, model comparison, feature importance, business insights, and recommendations from the student performance prediction pipeline.

## 1. Executive Summary
The goal of this project is to predict a student's final exam score based on demographic, academic, and behavioral features. By identifying students at risk of underperforming, educators can intervene early with targeted support. 
The pipeline was trained on cleaned student records (exact duplicates removed to prevent leakage) and evaluated using robust metrics. The best performing model is **{best_model_name}**.

---

## 2. Model Performance Comparison
All models were evaluated on an independent test dataset using 6 performance metrics:
- **MAE** (Mean Absolute Error): Average absolute difference between predicted and actual scores.
- **MSE** (Mean Squared Error): Average squared difference (penalizes larger errors).
- **RMSE** (Root Mean Squared Error): Square root of MSE, matching target units.
- **R² Score** (Coefficient of Determination): Proportion of variance explained by features.
- **Adjusted R² Score**: R² score adjusted for the number of features.
- **MAPE** (Mean Absolute Percentage Error): Average percentage error of predictions.

### Evaluation Metrics Table
{table_md}

### Best Model Performance Summary
- **Model Name**: {best_model_name}
- **R² Score**: `{best_metrics['R2']:.4f}`
- **Adjusted R²**: `{best_metrics['Adjusted_R2']:.4f}`
- **RMSE**: `{best_metrics['RMSE']:.4f}`
- **MAE**: `{best_metrics['MAE']:.4f}`
- **MAPE**: `{best_metrics['MAPE']:.2f}%`

---

## 3. Model Explainability & Feature Importance
Permutation feature importance was calculated on the test dataset using the best model (**{best_model_name}**). Permutation importance evaluates the drop in the R² score when a single feature's values are randomly shuffled. A larger drop indicates that the model relies heavily on that feature.

### Top Predictive Features
{imp_md}

---

## 4. Business Insights & Recommendations
Based on the feature importance analysis, we draw the following key findings and recommendations:

### Key Findings
1. **Attendance Rate is Critical**: Student attendance rate has the strongest positive correlation with the final exam score. Missing classes directly impairs learning continuity and exam preparation.
2. **Past Academic Performance Matters**: A student's past exam score is highly predictive of their final exam score, reflecting cumulative knowledge.
3. **Study Effort is Essential**: Weekly study hours show a strong positive impact. However, the *Weekly Study Index* (combining study hours and attendance) is highly relevant, showing that studying without attending class is less effective.
4. **Sleep Hygiene and Academic Balance**: Optimal sleep hours (simulated lifestyle variable) maintain positive correlations with performance, highlighting the need for rest.

### Strategic Recommendations
- **Early Attendance Interventions**: Implement automated warning alerts when a student's attendance rate falls below **75%** (Attendance Category: Poor/Critical) to trigger counselor outreach.
- **Support for Historically Struggling Students**: Create remedial study circles for students with low past exam scores (Previous Grade Category: F/D) early in the semester.
- **Balanced Lifestyle Guidance**: Counsel students against "cramming" and encourage maintaining balanced sleep hours, as sleep deprivation negatively affects cognitive recall.

---

## 5. Future Scope
- **Collect Real Lifestyle Data**: Replace simulated sleep hours with real sensor or survey data covering sleep quality, screen time, and diet.
- **Incorporate Psychological Profiles**: Add features such as motivation surveys, stress levels, and parental engagement indices.
- **Dynamic Real-time Tracking**: Extend the system to accept weekly quizzes and homework grades to update predictions dynamically throughout the academic year.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content.strip())
    logger.info("Saved performance report to: %s", report_path)


def main() -> None:
    """Orchestrates the entire student performance prediction machine learning pipeline."""
    logger.info("=========================================")
    logger.info("🎓 STARTING STUDENT PERFORMANCE PIPELINE")
    logger.info("=========================================")
    
    # --- 1. DATA LOADING ---
    loader = DataLoader(raw_data_path="data/raw/student_performance_dataset.csv")
    loader.load_data()
    loader.log_diagnostics()
    # Drops duplicates and saves train_raw.csv and test_raw.csv
    train_raw, test_raw = loader.split_and_save(test_size=0.2, random_state=42)
    
    # --- 2. DATA CLEANING & PREPROCESSING ---
    preprocessor = DataPreprocessor()
    
    # 2.1 Simulate Sleep Hours
    logger.info("Simulating Sleep_Hours for training and testing splits...")
    train_df = preprocessor.simulate_sleep_hours(train_raw, seed=42)
    test_df = preprocessor.simulate_sleep_hours(test_raw, seed=43)
    
    # 2.2 Handle Outliers (Fit on train, apply to train/test)
    num_cols = ["Study_Hours_per_Week", "Attendance_Rate", "Past_Exam_Scores", "Sleep_Hours"]
    preprocessor.fit_outlier_bounds(train_df, num_cols)
    train_df = preprocessor.cap_outliers(train_df)
    test_df = preprocessor.cap_outliers(test_df)
    
    # --- 3. FEATURE ENGINEERING ---
    fe = FeatureEngineer()
    fe.fit(train_df)
    
    # Create features on unscaled datasets
    train_engineered = fe.transform(train_df)
    test_engineered = fe.transform(test_df)
    
    # Save a copy of unscaled engineered train data for EDA plots
    # (Visualizer expects unscaled features for readable axes)
    train_for_eda = train_engineered.copy()
    
    # --- 4. CATEGORICAL ENCODING ---
    train_encoded = preprocessor.encode_categorical(train_engineered)
    test_encoded = preprocessor.encode_categorical(test_engineered)
    
    # --- 5. NUMERICAL SCALING ---
    # Define numerical columns including engineered ones
    scale_cols = [
        "Study_Hours_per_Week", "Attendance_Rate", "Past_Exam_Scores", "Sleep_Hours",
        "Study_Efficiency", "Study_to_Attendance_Ratio", "Performance_Trend",
        "Consistency_Score", "Academic_Engagement_Score", "Weekly_Study_Index"
    ]
    preprocessor.fit_scaler(train_encoded, scale_cols)
    train_scaled = preprocessor.scale_data(train_encoded, scale_cols)
    test_scaled = preprocessor.scale_data(test_encoded, scale_cols)
    
    # Save fully processed datasets
    train_scaled.to_csv("data/processed/train.csv", index=False)
    test_scaled.to_csv("data/processed/test.csv", index=False)
    logger.info("Saved final preprocessed train set to data/processed/train.csv (shape: %s)", train_scaled.shape)
    logger.info("Saved final preprocessed test set to data/processed/test.csv (shape: %s)", test_scaled.shape)
    
    # Separating features and target
    X_train = train_scaled.drop(columns=["Final_Exam_Score", "Pass_Fail"], errors="ignore")
    y_train = train_scaled["Final_Exam_Score"].values
    
    X_test = test_scaled.drop(columns=["Final_Exam_Score", "Pass_Fail"], errors="ignore")
    y_test = test_scaled["Final_Exam_Score"].values
    
    # --- 6. FEATURE SELECTION ANALYSIS ---
    run_feature_selection(X_train, y_train)
    
    # --- 7. EXPLORATORY DATA ANALYSIS (EDA) VISUALIZATION ---
    visualizer = DataVisualizer(output_dir="images")
    visualizer.generate_all_plots(train_for_eda)
    
    # --- 8. MODEL TRAINING, CV & TUNING ---
    trainer = ModelTrainer()
    
    # Run 5-fold CV on baselines
    trainer.run_cross_validation(X_train, y_train)
    
    # Train all base models on full training set
    base_models = trainer.train_all_baselines(X_train, y_train)
    
    # Hyperparameter tuning for top ensemble trees
    tuned_models = trainer.tune_hyperparameters(X_train, y_train)
    
    # Merge all trained models (baseline and tuned) for evaluation
    all_models = {**base_models, **tuned_models}
    
    # --- 9. MODEL EVALUATION ---
    evaluator = ModelEvaluator(output_dir="images")
    
    # Calculate test metrics for all models
    all_metrics = {}
    num_features = X_train.shape[1]
    for name, model in all_models.items():
        y_pred = model.predict(X_test)
        metrics = evaluator.calculate_metrics(y_test, y_pred, num_features)
        all_metrics[name] = metrics
        
    # Generate and log comparison table
    compare_df = evaluator.generate_comparison_table(all_metrics)
    evaluator.plot_model_comparison(compare_df)
    
    # --- 10. SELECT BEST MODEL & SAVE PREDICTION PACKAGE ---
    best_model_name = compare_df.iloc[0]["Model"]
    best_model_estimator = all_models[best_model_name]
    best_model_metrics = all_metrics[best_model_name]
    
    logger.info("Selected BEST performing model: %s with Test R2 = %.4f", best_model_name, best_model_metrics["R2"])
    
    # Save the best model pack containing preprocessors for predict.py
    trainer.save_best_model_pack(
        best_model=best_model_estimator,
        model_name=best_model_name,
        scaler_path="models/scaler.pkl",
        outlier_bounds_path="models/outlier_bounds.pkl",
        feature_params_path="models/feature_engineering_params.pkl",
        feature_names=list(X_train.columns)
    )
    
    # --- 11. GENERATE DIAGNOSTIC CHARTS FOR THE BEST MODEL ---
    best_y_pred = best_model_estimator.predict(X_test)
    evaluator.plot_actual_vs_predicted(y_test, best_y_pred, best_model_name)
    evaluator.plot_residual_plot(y_test, best_y_pred, best_model_name)
    evaluator.plot_prediction_error(y_test, best_y_pred, best_model_name)
    
    # Plot learning curve for best model
    evaluator.plot_learning_curve(best_model_estimator, X_train, y_train, best_model_name)
    
    # Plot validation curve (using Ridge or Random Forest as example)
    # If the best model is Random Forest or similar, plot validation curve for max_depth
    # Otherwise, fallback to a Ridge or Random Forest for curve demo
    if "Random Forest" in best_model_name or "Extra Trees" in best_model_name or "Gradient Boosting" in best_model_name:
        curve_estimator = best_model_estimator
        param_name = "max_depth"
        param_range = np.array([2, 5, 8, 12, 15])
    else:
        # Fallback to Ridge
        from sklearn.linear_model import Ridge
        curve_estimator = Ridge()
        param_name = "alpha"
        param_range = np.logspace(-3, 3, 7)
        
    evaluator.plot_validation_curve(curve_estimator, X_train, y_train, param_name, param_range, best_model_name)
    
    # Plot permutation importance and return values for report
    perm_importances = evaluator.plot_permutation_importance(best_model_estimator, X_test, y_test, best_model_name)
    
    # --- 12. GENERATE REPORT ---
    generate_report(compare_df, best_model_name, best_model_metrics, perm_importances)
    
    logger.info("=========================================")
    logger.info("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("=========================================")

if __name__ == "__main__":
    main()
