import os
from typing import Any
import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from src.utils import setup_logging, save_artifact

logger = setup_logging()

class ModelTrainer:
    """
    Trains, cross-validates, and tunes multiple regression algorithms 
    to select the best student performance predictor.
    """
    def __init__(self, models_dir: str = "models", random_state: int = 42):
        self.models_dir = models_dir
        self.random_state = random_state
        self.cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
        
        # Initialize primary algorithms
        self.models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Lasso Regression": Lasso(alpha=0.1),
            "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
            "Decision Tree": DecisionTreeRegressor(random_state=random_state, max_depth=5),
            "Random Forest": RandomForestRegressor(random_state=random_state, n_estimators=100),
            "Extra Trees": ExtraTreesRegressor(random_state=random_state, n_estimators=100),
            "Gradient Boosting": GradientBoostingRegressor(random_state=random_state, n_estimators=100),
            "AdaBoost": AdaBoostRegressor(random_state=random_state, n_estimators=100)
        }
        
        # Check and import advanced algorithms if installed
        try:
            from xgboost import XGBRegressor
            self.models["XGBoost"] = XGBRegressor(random_state=random_state, n_estimators=100)
            logger.info("XGBoost is available and added to the model training list.")
        except ImportError:
            logger.info("XGBoost not available. Skipping.")
            
        try:
            from lightgbm import LGBMRegressor
            # verbose=-1 suppresses unnecessary warnings
            self.models["LightGBM"] = LGBMRegressor(random_state=random_state, n_estimators=100, verbose=-1)
            logger.info("LightGBM is available and added to the model training list.")
        except ImportError:
            logger.info("LightGBM not available. Skipping.")
            
        try:
            from catboost import CatBoostRegressor
            self.models["CatBoost"] = CatBoostRegressor(random_state=random_state, iterations=100, verbose=0)
            logger.info("CatBoost is available and added to the model training list.")
        except ImportError:
            logger.info("CatBoost not available. Skipping.")

    def run_cross_validation(self, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
        """
        Runs 5-fold cross-validation on all defined models and returns average R2 scores.
        """
        logger.info("Running 5-fold cross-validation on all base models...")
        cv_scores = {}
        for name, model in self.models.items():
            scores = cross_val_score(model, X, y, cv=self.cv, scoring='r2', n_jobs=-1)
            mean_score = float(np.mean(scores))
            cv_scores[name] = mean_score
            logger.info(" - %s Average CV R2: %.4f", name, mean_score)
        return cv_scores

    def train_all_baselines(self, X_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, Any]:
        """
        Trains all baseline models on the training dataset.
        """
        logger.info("Training baseline models on the training set...")
        trained_models = {}
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            trained_models[name] = model
            logger.info(" - Trained %s", name)
        return trained_models

    def tune_hyperparameters(self, X_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, Any]:
        """
        Performs GridSearchCV to tune Random Forest, Gradient Boosting, and Extra Trees.
        """
        logger.info("Starting hyperparameter tuning with GridSearchCV...")
        tuned_models = {}
        
        # Grid parameters
        grids = {
            "Random Forest": {
                "estimator": RandomForestRegressor(random_state=self.random_state),
                "params": {
                    "n_estimators": [100, 200],
                    "max_depth": [5, 8, None],
                    "min_samples_split": [2, 5, 10]
                }
            },
            "Gradient Boosting": {
                "estimator": GradientBoostingRegressor(random_state=self.random_state),
                "params": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.1, 0.2],
                    "max_depth": [3, 5]
                }
            },
            "Extra Trees": {
                "estimator": ExtraTreesRegressor(random_state=self.random_state),
                "params": {
                    "n_estimators": [100, 200],
                    "max_depth": [5, 8, None],
                    "min_samples_split": [2, 5, 10]
                }
            }
        }
        
        for name, config in grids.items():
            logger.info("Tuning %s...", name)
            grid_search = GridSearchCV(
                estimator=config["estimator"],
                param_grid=config["params"],
                cv=self.cv,
                scoring="r2",
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train)
            logger.info("Best parameters for %s: %s", name, grid_search.best_params_)
            logger.info("Best CV R2 for %s: %.4f", name, grid_search.best_score_)
            tuned_models[f"Tuned {name}"] = grid_search.best_estimator_
            
        return tuned_models

    def save_best_model_pack(self, best_model: Any, model_name: str, scaler_path: str, 
                             outlier_bounds_path: str, feature_params_path: str, 
                             feature_names: list[str]) -> None:
        """
        Saves the best model, feature list, and preprocessing assets together in a single pickle pack.
        """
        import joblib
        logger.info("Packaging best model '%s' and preprocessing assets...", model_name)
        
        # Load preprocessors if they exist
        scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
        outlier_bounds = joblib.load(outlier_bounds_path) if os.path.exists(outlier_bounds_path) else {}
        feature_params = joblib.load(feature_params_path) if os.path.exists(feature_params_path) else {}
        
        model_pack = {
            "model_name": model_name,
            "model": best_model,
            "scaler": scaler,
            "outlier_bounds": outlier_bounds,
            "feature_engineering_params": feature_params,
            "feature_names": feature_names
        }
        
        best_model_path = os.path.join(self.models_dir, "best_model.pkl")
        save_artifact(model_pack, best_model_path)
        logger.info("Complete prediction pack saved successfully to: %s", best_model_path)
