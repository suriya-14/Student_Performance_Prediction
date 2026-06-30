import os
from typing import Any
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.inspection import permutation_importance
from src.utils import setup_logging

logger = setup_logging()

class ModelEvaluator:
    """
    Evaluates regression models using 6 performance metrics and
    generates 7 standard diagnostic plots.
    """
    def __init__(self, output_dir: str = "images"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def _save_and_close(self, filename: str) -> None:
        """Saves current figure and closes it."""
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=200, bbox_inches='tight')
        plt.close()
        logger.info("Saved evaluation plot: %s", path)

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, num_features: int) -> dict[str, float]:
        """
        Computes MAE, MSE, RMSE, R2, Adjusted R2, and MAPE.
        """
        n = len(y_true)
        p = num_features
        
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))
        
        # Adjusted R2
        if n - p - 1 > 0:
            adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - p - 1))
        else:
            adj_r2 = r2
            
        # MAPE (Mean Absolute Percentage Error)
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
        
        return {
            "MAE": round(mae, 4),
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "Adjusted_R2": round(adj_r2, 4),
            "MAPE": round(mape, 4)
        }

    def generate_comparison_table(self, model_metrics: dict[str, dict[str, float]]) -> pd.DataFrame:
        """
        Creates a comparison table for all models, sorted by R2 score in descending order.
        """
        rows = []
        for name, metrics in model_metrics.items():
            row = {"Model": name}
            row.update(metrics)
            rows.append(row)
            
        df_compare = pd.DataFrame(rows)
        df_compare = df_compare.sort_values(by="R2", ascending=False).reset_index(drop=True)
        
        logger.info("Generated model comparison table sorted by R2:\n%s", df_compare.to_string())
        return df_compare

    def plot_actual_vs_predicted(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        """Plot Actual vs Predicted Scores."""
        plt.figure(figsize=(7, 6))
        sns.scatterplot(x=y_true, y=y_pred, color="dodgerblue", alpha=0.7)
        # Identity line
        min_val = min(y_true.min(), y_pred.min()) - 1
        max_val = max(y_true.max(), y_pred.max()) + 1
        plt.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", linewidth=2)
        
        plt.xlim(min_val, max_val)
        plt.ylim(min_val, max_val)
        plt.title(f"Actual vs Predicted Final Score ({model_name})")
        plt.xlabel("Actual Exam Score")
        plt.ylabel("Predicted Exam Score")
        self._save_and_close("eval_1_actual_vs_predicted.png")

    def plot_residual_plot(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        """Plot Residuals vs Predicted Values."""
        plt.figure(figsize=(7, 6))
        residuals = y_true - y_pred
        sns.scatterplot(x=y_pred, y=residuals, color="darkorange", alpha=0.7)
        plt.axhline(y=0, color="black", linestyle="--", linewidth=1.5)
        
        plt.title(f"Residual Plot ({model_name})")
        plt.xlabel("Predicted Exam Score")
        plt.ylabel("Residual (Actual - Predicted)")
        self._save_and_close("eval_2_residual_plot.png")

    def plot_prediction_error(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
        """Plot prediction error (scatter of residuals)."""
        plt.figure(figsize=(7, 6))
        residuals = y_true - y_pred
        sns.histplot(residuals, kde=True, color="mediumpurple", bins=15)
        plt.axvline(x=0, color="black", linestyle="--", linewidth=1.5)
        
        plt.title(f"Prediction Error (Residuals Distribution - {model_name})")
        plt.xlabel("Prediction Residual")
        plt.ylabel("Frequency")
        self._save_and_close("eval_3_prediction_error.png")

    def plot_learning_curve(self, estimator: Any, X: pd.DataFrame, y: np.ndarray, model_name: str) -> None:
        """Generates Learning Curve plot using 5-fold cross-validation."""
        logger.info("Computing learning curve for %s...", model_name)
        train_sizes, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=5, scoring='r2', n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 5), random_state=42
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        plt.figure(figsize=(8, 5))
        plt.plot(train_sizes, train_mean, 'o-', color="red", label="Training Score")
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="red")
        plt.plot(train_sizes, test_mean, 'o-', color="green", label="Cross-Validation Score")
        plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="green")
        
        plt.title(f"Learning Curve ({model_name})")
        plt.xlabel("Training Examples")
        plt.ylabel("R2 Score")
        plt.legend(loc="best")
        plt.ylim(0, 1.1)
        self._save_and_close("eval_4_learning_curve.png")

    def plot_validation_curve(self, estimator: Any, X: pd.DataFrame, y: np.ndarray, 
                              param_name: str, param_range: np.ndarray, model_name: str) -> None:
        """Generates Validation Curve plot."""
        logger.info("Computing validation curve for %s on param '%s'...", model_name, param_name)
        train_scores, test_scores = validation_curve(
            estimator, X, y, param_name=param_name, param_range=param_range,
            cv=5, scoring='r2', n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        plt.figure(figsize=(8, 5))
        plt.semilogx(param_range, train_mean, 'o-', color="red", label="Training Score")
        plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.1, color="red")
        plt.semilogx(param_range, test_mean, 'o-', color="green", label="Cross-Validation Score")
        plt.fill_between(param_range, test_mean - test_std, test_mean + test_std, alpha=0.1, color="green")
        
        plt.title(f"Validation Curve ({model_name})")
        plt.xlabel(param_name)
        plt.ylabel("R2 Score")
        plt.legend(loc="best")
        plt.ylim(0, 1.1)
        self._save_and_close("eval_5_validation_curve.png")

    def plot_permutation_importance(self, estimator: Any, X_test: pd.DataFrame, y_test: np.ndarray, model_name: str) -> dict[str, float]:
        """Calculates and plots Permutation Feature Importance on test data."""
        logger.info("Computing permutation feature importance on test data...")
        result = permutation_importance(estimator, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        
        sorted_importances_idx = result.importances_mean.argsort()[::-1]
        sorted_features = X_test.columns[sorted_importances_idx]
        sorted_means = result.importances_mean[sorted_importances_idx]
        sorted_stds = result.importances_std[sorted_importances_idx]
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=sorted_means, y=sorted_features, palette="viridis")
        # Add error bars representing standard deviations
        plt.errorbar(x=sorted_means, y=np.arange(len(sorted_features)), xerr=sorted_stds, fmt='none', color='black', alpha=0.5)
        
        plt.title(f"Permutation Feature Importance on Test Set ({model_name})")
        plt.xlabel("Mean Drop in R2 Score")
        plt.ylabel("Features")
        self._save_and_close("eval_6_permutation_importance.png")
        
        return dict(zip(sorted_features, sorted_means))

    def plot_model_comparison(self, comparison_df: pd.DataFrame) -> None:
        """Plots comparison bar chart of R2 scores of all models."""
        plt.figure(figsize=(10, 6))
        sns.barplot(x="R2", y="Model", data=comparison_df, palette="coolwarm")
        plt.title("Model Comparison (R2 Score on Test Set)")
        plt.xlabel("R2 Score")
        plt.ylabel("Algorithm")
        plt.xlim(0, 1.05)
        
        # Annotate actual values on the bars
        for index, row in comparison_df.iterrows():
            plt.text(row["R2"] + 0.01, index, f"{row['R2']:.4f}", va='center', fontweight='bold', fontsize=9)
            
        self._save_and_close("eval_7_model_comparison_chart.png")
