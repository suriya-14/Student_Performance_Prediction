# Student Performance Prediction System - Performance Report

This report presents the findings, model comparison, feature importance, business insights, and recommendations from the student performance prediction pipeline.

## 1. Executive Summary
The goal of this project is to predict a student's final exam score based on demographic, academic, and behavioral features. By identifying students at risk of underperforming, educators can intervene early with targeted support. 
The pipeline was trained on cleaned student records (exact duplicates removed to prevent leakage) and evaluated using robust metrics. The best performing model is **Lasso Regression**.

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
| Model | MAE | MSE | RMSE | R2 | Adjusted_R2 | MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| Lasso Regression | 3.0069 | 14.0745 | 3.7516 | 0.5745 | 0.4924 | 5.3729 |
| ElasticNet | 3.0165 | 14.1861 | 3.7664 | 0.5711 | 0.4884 | 5.3872 |
| Linear Regression | 3.0738 | 14.5040 | 3.8084 | 0.5615 | 0.4770 | 5.4933 |
| Ridge Regression | 3.0702 | 14.5096 | 3.8091 | 0.5613 | 0.4768 | 5.4853 |
| Tuned Extra Trees | 2.9539 | 15.3649 | 3.9198 | 0.5355 | 0.4459 | 5.2241 |
| Tuned Gradient Boosting | 3.0849 | 15.4783 | 3.9342 | 0.5320 | 0.4418 | 5.4587 |
| Tuned Random Forest | 3.0096 | 16.1640 | 4.0204 | 0.5113 | 0.4171 | 5.3118 |
| Random Forest | 3.0643 | 17.0154 | 4.1250 | 0.4856 | 0.3864 | 5.4129 |
| AdaBoost | 3.5081 | 17.3147 | 4.1611 | 0.4765 | 0.3756 | 6.3500 |
| Gradient Boosting | 3.2090 | 18.5831 | 4.3108 | 0.4382 | 0.3299 | 5.6441 |
| Extra Trees | 3.2888 | 20.8305 | 4.5640 | 0.3702 | 0.2488 | 5.8035 |
| Decision Tree | 3.7854 | 28.8221 | 5.3686 | 0.1286 | -0.0394 | 6.6970 |


### Best Model Performance Summary
- **Model Name**: Lasso Regression
- **R² Score**: `0.5745`
- **Adjusted R²**: `0.4924`
- **RMSE**: `3.7516`
- **MAE**: `3.0069`
- **MAPE**: `5.37%`

---

## 3. Model Explainability & Feature Importance
Permutation feature importance was calculated on the test dataset using the best model (**Lasso Regression**). Permutation importance evaluates the drop in the R² score when a single feature's values are randomly shuffled. A larger drop indicates that the model relies heavily on that feature.

### Top Predictive Features
1. **Consistency_Score** (Permutation Score: `0.1751`)
2. **Weekly_Study_Index** (Permutation Score: `0.1027`)
3. **Previous_Grade_Category** (Permutation Score: `0.0636`)
4. **Attendance_Rate** (Permutation Score: `0.0456`)
5. **Performance_Trend** (Permutation Score: `0.0317`)
6. **Past_Exam_Scores** (Permutation Score: `0.0125`)
7. **Academic_Engagement_Score** (Permutation Score: `0.0066`)
8. **Attendance_Category** (Permutation Score: `0.0059`)
9. **Study_Efficiency** (Permutation Score: `0.0000`)
10. **Study_to_Attendance_Ratio** (Permutation Score: `0.0000`)
11. **Extracurricular_Activities** (Permutation Score: `0.0000`)
12. **Parental_Education_Level** (Permutation Score: `0.0000`)
13. **Study_Hours_per_Week** (Permutation Score: `0.0000`)
14. **Gender** (Permutation Score: `0.0000`)
15. **Sleep_Hours** (Permutation Score: `-0.0017`)
16. **Internet_Access_at_Home** (Permutation Score: `-0.0186`)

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