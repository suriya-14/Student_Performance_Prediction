import os
import logging
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend to prevent popup issues
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from src.utils import setup_logging

logger = setup_logging()

class DataVisualizer:
    """
    Generates and saves 20+ professional, publication-quality visualizations
    for exploratory data analysis and model performance.
    """
    def __init__(self, output_dir: str = "images"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Apply premium styling
        sns.set_theme(style="whitegrid")
        plt.rcParams.update({
            'font.size': 11,
            'axes.labelsize': 12,
            'axes.titlesize': 14,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'figure.titlesize': 16,
            'figure.dpi': 150,
            'savefig.bbox': 'tight'
        })
        self.palette = sns.color_palette("muted")

    def _save_and_close(self, filename: str) -> None:
        """Saves current figure and closes it to prevent memory leaks."""
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=200)
        plt.close()
        logger.info("Saved plot: %s", path)

    def generate_all_plots(self, df_cleaned_engineered: pd.DataFrame) -> None:
        """
        Executes all 20 visualization routines.
        
        Args:
            df_cleaned_engineered (pd.DataFrame): Preprocessed dataframe with engineered features.
        """
        logger.info("Generating all 20 EDA and feature plots...")
        df = df_cleaned_engineered.copy()
        
        # Helper to map numeric back to category names for better plot labels
        # Parental Edu: 0: HS, 1: Bach, 2: Mast, 3: PhD
        edu_labels = {0: "High School", 1: "Bachelors", 2: "Masters", 3: "PhD"}
        if "Parental_Education_Level" in df.columns and df["Parental_Education_Level"].dtype != object:
            df["Parental_Education_Level_Label"] = df["Parental_Education_Level"].map(edu_labels)
        else:
            df["Parental_Education_Level_Label"] = df["Parental_Education_Level"]

        # Gender: 1: Male, 0: Female
        gender_labels = {1: "Male", 0: "Female"}
        if "Gender" in df.columns and df["Gender"].dtype != object:
            df["Gender_Label"] = df["Gender"].map(gender_labels)
        else:
            df["Gender_Label"] = df["Gender"]
            
        # Pass_Fail: 1: Pass, 0: Fail
        pass_labels = {1: "Pass", 0: "Fail"}
        if "Pass_Fail" in df.columns and df["Pass_Fail"].dtype != object:
            df["Pass_Fail_Label"] = df["Pass_Fail"].map(pass_labels)
        else:
            df["Pass_Fail_Label"] = df["Pass_Fail"]

        # Extracurriculars: 1: Yes, 0: No
        yes_no_labels = {1: "Yes", 0: "No"}
        for col in ["Extracurricular_Activities", "Internet_Access_at_Home"]:
            if col in df.columns and df[col].dtype != object:
                df[col + "_Label"] = df[col].map(yes_no_labels)
            else:
                df[col + "_Label"] = df[col]

        # 1. Histogram of Final Exam Scores
        plt.figure(figsize=(8, 5))
        sns.histplot(df["Final_Exam_Score"], bins=15, kde=False, color="skyblue", edgecolor="gray")
        plt.title("Distribution of Final Exam Scores")
        plt.xlabel("Final Exam Score")
        plt.ylabel("Number of Students")
        self._save_and_close("1_histogram_final_score.png")

        # 2. KDE Plot of Study Hours per Week
        plt.figure(figsize=(8, 5))
        sns.kdeplot(df["Study_Hours_per_Week"], fill=True, color="teal")
        plt.title("Kernel Density Estimate (KDE) of Study Hours per Week")
        plt.xlabel("Study Hours per Week")
        plt.ylabel("Density")
        self._save_and_close("2_kde_study_hours.png")

        # 3. Box Plot: Final Exam Score by Parental Education Level
        plt.figure(figsize=(9, 5))
        # Ensure order
        order = ["High School", "Bachelors", "Masters", "PhD"]
        sns.boxplot(x="Parental_Education_Level_Label", y="Final_Exam_Score", data=df, order=order, palette="Pastel1")
        plt.title("Final Exam Score by Parental Education Level")
        plt.xlabel("Parental Education Level")
        plt.ylabel("Final Exam Score")
        self._save_and_close("3_boxplot_parental_education.png")

        # 4. Violin Plot: Final Exam Score by Gender
        plt.figure(figsize=(8, 5))
        sns.violinplot(x="Gender_Label", y="Final_Exam_Score", data=df, palette="muted", split=True)
        plt.title("Final Exam Score Distribution by Gender")
        plt.xlabel("Gender")
        plt.ylabel("Final Exam Score")
        self._save_and_close("4_violinplot_gender.png")

        # 5. Count Plot: Student count by Parental Education Level
        plt.figure(figsize=(9, 5))
        sns.countplot(x="Parental_Education_Level_Label", data=df, order=order, palette="Set2")
        plt.title("Student Distribution by Parental Education Level")
        plt.xlabel("Parental Education Level")
        plt.ylabel("Count")
        self._save_and_close("5_countplot_parental_education.png")

        # 6. Pie Chart: Pass vs Fail Rate
        plt.figure(figsize=(6, 6))
        pass_fail_counts = df["Pass_Fail_Label"].value_counts()
        plt.pie(pass_fail_counts, labels=pass_fail_counts.index, autopct='%1.1f%%', 
                startangle=140, colors=["lightgreen", "lightcoral"], explode=(0.05, 0))
        plt.title("Student Overall Pass vs Fail Rate (Threshold: >=60)")
        self._save_and_close("6_piechart_pass_fail.png")

        # 7. Correlation Heatmap of original numerical features
        plt.figure(figsize=(8, 6))
        orig_num_cols = ["Study_Hours_per_Week", "Attendance_Rate", "Past_Exam_Scores", "Sleep_Hours", "Final_Exam_Score"]
        corr = df[orig_num_cols].corr()
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5, vmin=-1, vmax=1)
        plt.title("Correlation Matrix (Numerical Features)")
        self._save_and_close("7_correlation_heatmap.png")

        # 8. Scatter Plot: Study Hours vs Final Exam Score
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x="Study_Hours_per_Week", y="Final_Exam_Score", data=df, hue="Pass_Fail_Label", palette={"Pass":"green", "Fail":"red"}, alpha=0.7)
        plt.title("Study Hours vs Final Exam Score")
        plt.xlabel("Study Hours per Week")
        plt.ylabel("Final Exam Score")
        self._save_and_close("8_scatter_study_vs_final.png")

        # 9. Pair Plot of key numerical features
        pairplot_fig = sns.pairplot(df[orig_num_cols], hue="Final_Exam_Score", palette="viridis")
        pairplot_fig.fig.suptitle("Pairwise Relationships of Key Numerical Features", y=1.02)
        pairplot_fig.savefig(os.path.join(self.output_dir, "9_pairplot.png"), dpi=200)
        plt.close()
        logger.info("Saved plot: 9_pairplot.png")

        # 10. Regression Plot: Attendance Rate vs Final Exam Score
        plt.figure(figsize=(8, 5))
        sns.regplot(x="Attendance_Rate", y="Final_Exam_Score", data=df, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
        plt.title("Attendance Rate vs Final Exam Score")
        plt.xlabel("Attendance Rate (%)")
        plt.ylabel("Final Exam Score")
        self._save_and_close("10_regplot_attendance_vs_final.png")

        # 11. Joint Plot: Study Hours and Attendance Rate
        joint = sns.jointplot(x="Study_Hours_per_Week", y="Attendance_Rate", data=df, kind="hex", color="purple")
        joint.fig.suptitle("Joint Distribution of Study Hours and Attendance Rate", y=1.02)
        joint.savefig(os.path.join(self.output_dir, "11_jointplot_study_attendance.png"), dpi=200)
        plt.close()
        logger.info("Saved plot: 11_jointplot_study_attendance.png")

        # 12. Distribution Plot: Past Exam Scores (KDE + Hist)
        plt.figure(figsize=(8, 5))
        sns.histplot(df["Past_Exam_Scores"], kde=True, color="orange")
        plt.title("Distribution of Past Exam Scores")
        plt.xlabel("Past Exam Scores")
        plt.ylabel("Density / Count")
        self._save_and_close("12_dist_past_exam_scores.png")

        # 13. Swarm/Box Plot: Final Exam Score by Extracurricular Activities
        plt.figure(figsize=(8, 5))
        sns.boxplot(x="Extracurricular_Activities_Label", y="Final_Exam_Score", data=df, palette="Set3")
        sns.stripplot(x="Extracurricular_Activities_Label", y="Final_Exam_Score", data=df, color="black", alpha=0.3, jitter=0.2)
        plt.title("Final Exam Score by Extracurricular Activities Participation")
        plt.xlabel("Extracurricular Activities")
        plt.ylabel("Final Exam Score")
        self._save_and_close("13_swarm_extracurricular.png")

        # 14. Strip Plot: Final Exam Score by Internet Access
        plt.figure(figsize=(8, 5))
        sns.stripplot(x="Internet_Access_at_Home_Label", y="Final_Exam_Score", data=df, jitter=True, size=5, palette="Set1", alpha=0.7)
        plt.title("Final Exam Score by Internet Access at Home")
        plt.xlabel("Internet Access at Home")
        plt.ylabel("Final Exam Score")
        self._save_and_close("14_stripplot_internet.png")

        # Prepare numerical matrices for baseline RF importance
        # Select numeric columns for model importance
        train_features = df.select_dtypes(include=[np.number]).drop(columns=["Final_Exam_Score", "Pass_Fail"], errors="ignore")
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(train_features, df["Final_Exam_Score"])
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # 15. Feature Importance bar plot from Random Forest
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importances[indices], y=train_features.columns[indices], palette="viridis")
        plt.title("Baseline Random Forest Feature Importance (Final Exam Score Target)")
        plt.xlabel("Importance Score")
        plt.ylabel("Features")
        self._save_and_close("15_rf_feature_importance.png")

        # 16. Correlation bar plot of all features with Target
        plt.figure(figsize=(10, 6))
        # Correlation of all numeric variables with Final_Exam_Score
        correlations = df.select_dtypes(include=[np.number]).corr()["Final_Exam_Score"].drop("Final_Exam_Score").sort_values()
        sns.barplot(x=correlations.values, y=correlations.index, palette="coolwarm")
        plt.title("Correlation of All Numeric Features with Final Exam Score")
        plt.xlabel("Correlation Coefficient")
        plt.ylabel("Features")
        self._save_and_close("16_correlation_with_target.png")

        # 17. Study Hours vs Final Exam Score with Regression line
        plt.figure(figsize=(8, 5))
        sns.regplot(x="Study_Hours_per_Week", y="Final_Exam_Score", data=df, 
                    scatter_kws={'alpha':0.4, 'color':'blue'}, line_kws={'color':'darkblue', 'linewidth': 2})
        plt.title("Relationship: Weekly Study Hours vs Final Exam Score")
        plt.xlabel("Study Hours per Week")
        plt.ylabel("Final Exam Score")
        self._save_and_close("17_study_hours_vs_score_reg.png")

        # 18. Attendance Rate vs Final Exam Score with Regression line
        plt.figure(figsize=(8, 5))
        sns.regplot(x="Attendance_Rate", y="Final_Exam_Score", data=df, 
                    scatter_kws={'alpha':0.4, 'color':'green'}, line_kws={'color':'darkgreen', 'linewidth': 2})
        plt.title("Relationship: Attendance Rate vs Final Exam Score")
        plt.xlabel("Attendance Rate (%)")
        plt.ylabel("Final Exam Score")
        self._save_and_close("18_attendance_vs_score_reg.png")

        # 19. Past Exam Scores vs Final Exam Score scatter plot
        plt.figure(figsize=(8, 5))
        sns.scatterplot(x="Past_Exam_Scores", y="Final_Exam_Score", data=df, hue="Pass_Fail_Label", 
                        palette={"Pass":"teal", "Fail":"coral"}, alpha=0.8)
        plt.title("Relationship: Past Exam Scores vs Final Exam Score")
        plt.xlabel("Past Exam Scores")
        plt.ylabel("Final Exam Score")
        self._save_and_close("19_past_scores_vs_score.png")

        # 20. Simulated Sleep Hours vs Final Exam Score scatter plot with trend line
        plt.figure(figsize=(8, 5))
        sns.regplot(x="Sleep_Hours", y="Final_Exam_Score", data=df, 
                    scatter_kws={'alpha':0.5, 'color':'teal'}, line_kws={'color':'navy', 'linewidth': 2})
        plt.title("Relationship: Simulated Sleep Hours vs Final Exam Score")
        plt.xlabel("Sleep Hours (Simulated)")
        plt.ylabel("Final Exam Score")
        self._save_and_close("20_sleep_hours_vs_score.png")

        logger.info("Successfully generated all 20 visualizations in directory '%s'", self.output_dir)
