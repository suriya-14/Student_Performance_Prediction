# 🎓 Student Performance Prediction using Machine Learning

An end-to-end, production-quality machine learning system that predicts a student's final exam score using demographic, academic, and lifestyle parameters. Designed as an industry-standard, modular Python project suitable for portfolios, interviews, and educational deployments.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Key Objectives](#-key-objectives)
- [Dataset Description](#-dataset-description)
- [Directory Structure](#-directory-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Instructions](#-usage-instructions)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Algorithms & Evaluation](#-algorithms--evaluation)
- [Results & Model Comparison](#-results--model-comparison)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 🔍 Project Overview
Predicting student academic outcomes allows educational institutions to offer early support to students at risk of academic failure. This project implements a robust machine learning system that handles raw data ingestion, outlier capping, custom feature engineering, model selection, hyperparameter tuning, permutation-based explainability, and visual performance evaluation. 

The system also packages a command-line interface (CLI) prediction utility and an interactive **Streamlit Dashboard** that renders predictions in a premium web layout.

---

## 🎯 Key Objectives
- **End-to-End Pipeline**: A single execution script (`main.py`) coordinates ingestion, preprocessing, engineering, feature selection, training, tuning, diagnostics, and reporting.
- **Aesthetic Visualizations**: Generates 20 distinct exploratory data analysis (EDA) plots and 7 model diagnostic plots.
- **Data Integrity**: Enforces strict train-test isolation and drops duplicate student records prior to splitting to prevent data leakage.
- **Explainable AI (XAI)**: Utilizes Permutation Feature Importance on test data to explain which factors drive prediction outcomes.
- **Production-grade Code**: Employs Python classes, type hints, proper logging (`pipeline.log`), and serialization helpers.

---

## 📊 Dataset Description
The dataset contains 708 rows originally (reduced to 500 unique student records after cleaning exact duplicates) with the following attributes:

| Column Name | Data Type | Description | Mappings / Category |
| :--- | :--- | :--- | :--- |
| `Student_ID` | Object | Unique identifier for each student | Dropped during training |
| `Gender` | Object | Student Gender | `Female` -> 0, `Male` -> 1 |
| `Study_Hours_per_Week` | Integer | Hours spent studying per week | Range: [10, 39] |
| `Attendance_Rate` | Float | Percentage of classes attended | Range: [50.1%, 99.9%] |
| `Past_Exam_Scores` | Integer | Previous test marks | Range: [50, 100] |
| `Parental_Education_Level` | Object | Highest education of parents | `High School` -> 0, `Bachelors` -> 1, `Masters` -> 2, `PhD` -> 3 |
| `Internet_Access_at_Home` | Object | Internet availability at home | `No` -> 0, `Yes` -> 1 |
| `Extracurricular_Activities` | Object | Participation in school clubs/sports | `No` -> 0, `Yes` -> 1 |
| `Final_Exam_Score` | Integer | Final exam outcome (Target) | Range: [50, 77] |
| `Pass_Fail` | Object | Derived target status (Threshold: >=60) | `Fail` -> 0, `Pass` -> 1 |
| `Sleep_Hours` | Float | Simulated lifestyle feature | Generated in Preprocessing |

---

## 📂 Directory Structure
```
Student_Performance_Prediction/
│
├── data/
│   ├── raw/
│   │   └── student_performance_dataset.csv  # Raw dataset
│   └── processed/
│       ├── train.csv                        # Scaled, processed training features
│       └── test.csv                         # Scaled, processed test features
│
├── notebooks/
│   └── EDA.ipynb                            # Interactive Jupyter Notebook for EDA
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py                       # Ingests raw data & splits train/test
│   ├── preprocessing.py                    # Cleans, handles outliers, maps categories
│   ├── feature_engineering.py              # Creates 8 new engineered features
│   ├── visualization.py                    # Exports 20+ professional plots
│   ├── train.py                            # Handles cross-validation & tuning
│   ├── evaluate.py                         # Computes test metrics & plots curves
│   ├── predict.py                          # CLI prediction utility
│   └── utils.py                            # Logging and pickle handlers
│
├── models/
│   ├── best_model.pkl                       # Pickled best model prediction pack
│   ├── scaler.pkl                           # Fitted StandardScaler
│   ├── outlier_bounds.pkl                   # Fitted IQR boundaries
│   └── feature_engineering_params.pkl       # Fitted group means
│
├── reports/
│   └── performance_report.md                # Generated markdown pipeline report
│
├── images/                                  # Holds 20 EDA & 7 evaluation PNG plots
│
├── app.py                                   # Streamlit Web Application
├── main.py                                  # Pipeline orchestrator
├── requirements.txt                         # Package dependencies
├── README.md                                # Project documentation
└── .gitignore                               # Ignored files list
```

---

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Student_Performance_Prediction
   ```

2. **Set up a virtual environment (Recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage Instructions

### 1. Run the End-to-End Pipeline
Execute the pipeline orchestrator to clean, engineer, select features, train/tune models, generate plots, and write the performance report:
```bash
python main.py
```
*Outputs will be saved to `data/processed/`, `models/`, `images/`, and `reports/`.*

### 2. Run Command-Line Predictions
Predict the exam score for an individual student by executing `src/predict.py`. If `--sleep_hours` is omitted, the model will simulate it:
```bash
python -m src.predict --gender Male --study_hours 32 --attendance 94.5 --past_scores 88 --parent_edu Masters --internet Yes --extracurricular No
```

### 3. Launch the Interactive Dashboard
Run the Streamlit web application to query predictions in real time:
```bash
streamlit run app.py
```

---

## ⚙️ Machine Learning Workflow
```mermaid
graph TD
    A[data/raw/dataset.csv] --> B[data_loader.py: Load & Split]
    B -->|train_raw.csv| C[preprocessing.py: Clean, Outliers, Sleep Sim]
    B -->|test_raw.csv| C
    C --> D[feature_engineering.py: Add 8 Features]
    D --> E[preprocessing.py: Categorical Enc & Scaling]
    E --> F[main.py: Feature Selection Analysis]
    E --> G[visualization.py: 20 EDA Plots]
    E --> H[train.py: 5-Fold CV & GridSearch Tuning]
    H --> I[evaluate.py: Metrics & 7 Diagnostic Plots]
    I --> J[utils.py: Save best_model.pkl Prediction Pack]
    J --> K[main.py: Save performance_report.md]
    J --> L[app.py: Streamlit App UI / CLI Predict]
```

---

## 🛠️ Algorithms & Evaluation

### Compared Models
The pipeline trains and compares the following algorithms:
1. **Linear Regression**
2. **Ridge Regression**
3. **Lasso Regression**
4. **ElasticNet**
5. **Decision Tree Regressor**
6. **Random Forest Regressor** (tuned)
7. **Extra Trees Regressor** (tuned)
8. **Gradient Boosting Regressor** (tuned)
9. **AdaBoost Regressor**

### Metric Specifications
Every model is tested on hold-out data using:
- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Root Mean Squared Error (RMSE)**
- **Coefficient of Determination ($R^2$)**
- **Adjusted $R^2$**
- **Mean Absolute Percentage Error (MAPE)**

---

## 📈 Results & Model Comparison
*Note: The table below represents the performance results. Run the pipeline (`python main.py`) to generate the active live rankings.*

Refer to the generated [performance_report.md](file:///s:/Student_Performance_Prediction/reports/performance_report.md) for detailed validation outcomes, permutation analysis, and charts.

### Screenshots Placeholder
The saved visual assets are exported directly in the [images/](file:///s:/Student_Performance_Prediction/images/) directory. Once you deploy, you can embed your dashboard interface mockups here.

---

## 🔮 Future Improvements
1. **Feature Expansion**: Capture behavioral factors such as library check-in frequencies, online learning portal clicks, and parental interaction indicators.
2. **Time-Series Analysis**: Predict final performance updates progressively at the end of each semester week.
3. **API Integration**: Wrap the prediction engine in a FastAPI application for deployment inside school information portals.

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
