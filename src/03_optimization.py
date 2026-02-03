"""
Script: 03_hyperparameter_tuning.py

Description:
    This script utilizes Bayesian Optimization (via Optuna) to fine-tune the 
    XGBoost regressor selected in the previous step.

"""

import os
import json
import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
import torch
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# Suppress Optuna's detailed logging for cleaner output
optuna.logging.set_verbosity(optuna.logging.WARNING)

def load_data(filepath_X, filepath_y, target_col):
    """Loads preprocessed feature matrices and target vectors."""
    if not os.path.exists(filepath_X) or not os.path.exists(filepath_y):
        raise FileNotFoundError(f"Data files not found. Ensure {filepath_X} exists.")

    X = pd.read_csv(filepath_X)
    y = pd.read_csv(filepath_y)[target_col]
    return X, y

def get_device_type():
    """Auto-detects if a GPU is available for XGBoost acceleration."""
    return "cuda" if torch.cuda.is_available() else "cpu"

def objective(trial, X, y):
    """
    The objective function for Optuna.
    
    It trains an XGBoost model with a specific set of hyperparameters suggested 
    by the trial and returns the Cross-Validation RMSE.
    """
    device = get_device_type()
    
    # Define search space based on best practices for high-dimensional tabular data
    params = {
        'objective': 'reg:squarederror',
        'tree_method': 'hist',
        'device': device,
        'eval_metric': 'rmse',
        'random_state': 42,
        
        # Structure of the trees:
        # Limit depth to prevent the model from memorizing noise.
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        
        # Learning dynamics:
        # A lower learning rate with more trees generally yields better generalization.
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'n_estimators': 1000,  # High cap; early stopping will determine actual count
        
        # Stochasticity (Row/Column Subsampling):
        # 'colsample_bytree' is critical for 273 features; 
        # it forces the model to consider different subsets of features, reducing correlation among trees.
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        
        # Regularization:
        # Essential for high-dimensional data to induce sparsity (L1) and control weights (L2).
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),  # L1 (Lasso)
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True), # L2 (Ridge)
    }
    
    # 5-Fold CV for robust error estimation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rmse_scores = []
    
    # Iterate manually to implement early_stopping correctly within CV
    for train_idx, val_idx in kf.split(X, y):
        X_train, X_valid = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[val_idx]
        
        model = xgb.XGBRegressor(**params, early_stopping_rounds=50)
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_valid, y_valid)],
            verbose=False
        )
        
        preds = model.predict(X_valid)
        rmse = np.sqrt(mean_squared_error(y_valid, preds))
        rmse_scores.append(rmse)
    
    return np.mean(rmse_scores)

def save_best_params(study, output_dir="model_artifacts"):
    """Saves the best hyperparameters to a JSON file for the final training script."""
    os.makedirs(output_dir, exist_ok=True)
    
    best_params = study.best_params
    
    # Optuna suggests parameters, but doesn't include the fixed ones 
    # Added fixed parameters back in so the next script can load this dict directly.
    best_params['n_estimators'] = 1000 
    best_params['objective'] = 'reg:squarederror'
    best_params['tree_method'] = 'hist'
    best_params['device'] = get_device_type()
    
    file_path = os.path.join(output_dir, "best_params.json")
    with open(file_path, "w") as f:
        json.dump(best_params, f, indent=4)
        
    print(f"\nSaved best parameters to '{file_path}'")


# MAIN EXECUTION LOOP

if __name__ == "__main__":
    print("--- [STEP 3] HYPERPARAMETER OPTIMIZATION ---")
    
    # 1. Load Data
    X, y = load_data("cleaned_data/X_clean.csv", "cleaned_data/y_clean.csv", "target01")
    
    # 2. Run Bayesian Optimization
    # Used a lambda to pass X and y into the objective function
    print(f"Starting Bayesian Optimization (30 Trials) on {get_device_type().upper()}...")
    
    study = optuna.create_study(direction='minimize')
    study.optimize(lambda trial: objective(trial, X, y), n_trials=30)

    print("\n--- OPTIMIZATION COMPLETE ---")
    print(f"Best RMSE: {study.best_value:.5f}")
    print("Best Hyperparameters found:")
    print(study.best_params)

    # 3. Save Artifacts
    save_best_params(study)