"""
Script: 02_model_selection.py

Description:
    This script performs initial model selection to identify the most suitable
    regressor for Target 01.

    We utilize 5-Fold Cross-Validation to ensure the stability of the RMSE metric,
    minimizing the risk of overfitting to a specific data split.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import torch  # Used only to check for GPU availability

# Set plotting style 
plt.style.use('seaborn-v0_8-whitegrid')

def load_data(filepath_X, filepath_y, target_col):
    """
    Loads preprocessed feature matrices and target vectors.
    
    Args:
        filepath_X (str): Path to feature CSV.
        filepath_y (str): Path to target CSV.
        target_col (str): The specific target column to isolate (e.g., 'target01').

    Returns:
        tuple: (X, y) pandas DataFrames/Series.
    """
    if not os.path.exists(filepath_X) or not os.path.exists(filepath_y):
        raise FileNotFoundError(f"Data files not found. Ensure {filepath_X} exists.")

    X = pd.read_csv(filepath_X)
    y = pd.read_csv(filepath_y)[target_col]
    
    print(f"--- Data Loaded successfully ---")
    print(f"Features: {X.shape[1]} | Samples: {X.shape[0]}")
    return X, y

def get_candidate_models():
    """
    Defines the dictionary of models to benchmark.
    
    Design Choice:
    1. Linear Regression: Included as a baseline. High error here confirms
       the non-linear nature of the dataset (Target 01).
    2. Random Forest: A robust bagging baseline that handles high variance.
    3. XGBoost: The primary candidate for this problem due to 
       its efficiency with high-dimensional data and regularization capabilities.
    """
    # Auto-detect GPU for XGBoost 
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"XGBoost configured to run on: {device_type.upper()}")

    models = {
        "Linear Regression": LinearRegression(),
        
        "Random Forest": RandomForestRegressor(
            n_estimators=50, 
            max_depth=10, 
            n_jobs=-1, 
            random_state=42
        ),
        
        "XGBoost": xgb.XGBRegressor(
            tree_method="hist", 
            device=device_type, 
            n_estimators=100, 
            max_depth=6, 
            random_state=42
        )
    }
    return models

def evaluate_models(X, y, models):
    """
    Runs 5-Fold Cross-Validation on all candidate models.
    
    Root Mean Squared Error is used as the primary metric because it
    penalizes large errors heavily
    """
    results = []
    
    # Fixed KFold seed 
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\n--- Starting Cross-Validation ---")
    
    for name, model in models.items():
        print(f"Testing {name}...", end=" ")
        try:
            # sklearn returns negative MSE for optimization purposes
            cv_scores = cross_val_score(
                model, X, y, cv=kf, scoring="neg_root_mean_squared_error"
            )
            rmse_scores = -cv_scores
            
            avg_rmse = rmse_scores.mean()
            std_rmse = rmse_scores.std()
            
            print(f"-> RMSE: {avg_rmse:.4f} (±{std_rmse:.4f})")
            
            results.append({
                "Model": name,
                "RMSE Mean": avg_rmse,
                "RMSE Std": std_rmse
            })
        except Exception as e:
            print(f"-> Failed: {e}")
            
    return pd.DataFrame(results).sort_values("RMSE Mean")

def plot_results(results_df, output_dir="plots"):
    """
    Generates a leaderboard bar chart with error bars to visualize model stability.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 4))
    
    # Error bars represent the Standard Deviation across the 5 folds
    bars = plt.barh(
        results_df["Model"], 
        results_df["RMSE Mean"], 
        xerr=results_df["RMSE Std"], 
        capsize=5, 
        color='teal',
        alpha=0.8
    )

    plt.title("Model Performance Comparison (Target 01)", fontsize=14)
    plt.xlabel("RMSE", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.5)

    # Annotate bars with specific values
    for bar in bars:
        width = bar.get_width()
        plt.text(
            width, 
            bar.get_y() + bar.get_height()/2, 
            f' {width:.4f}', 
            va='center', ha='left', fontsize=10, fontweight='bold'
        )

    plt.tight_layout()
    save_path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(save_path, dpi=300)
    print(f"\nPerformance plot saved to: {save_path}")

# MAIN EXECUTION FLOW

if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    # 1. Load Data
    X, y = load_data("cleaned_data/X_clean.csv", "cleaned_data/y_clean.csv", "target01")

    # 2. Define Models
    models = get_candidate_models()

    # 3. Evaluate
    leaderboard = evaluate_models(X, y, models)

    # 4. Save & Visualize
    leaderboard.to_csv("results/model_comparison.csv", index=False)
    print("\n--- FINAL LEADERBOARD ---")
    print(leaderboard)
    
    plot_results(leaderboard)