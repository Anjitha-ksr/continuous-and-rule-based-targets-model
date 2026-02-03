"""
Script: 04_final_inference.py

Description:
    This script executes the final training and inference phase for Target 01.
    
    Methodology:
    1. Load the optimal hyperparameters found via Bayesian Optimization.
    2. Retrain the XGBoost model on the FULL dataset (Train + Validation) to maximize the information available to the model
    3. Load the unseen Evaluation dataset (EVAL_21.csv).
    4. Enforce strict feature alignment between Train and Eval sets.
    5. Generate and save predictions for submission.

"""

import os
import json
import pandas as pd
import xgboost as xgb
import torch

# Configuration Constants
EVAL_INPUT_FILE = "EVAL_21.csv"
SUBMISSION_OUTPUT_FILE = "EVAL_target01_21.csv"
MODEL_ARTIFACT_PATH = "model_artifacts/final_model_target01.json"

def get_device_type():
    """Auto-detects if a GPU is available."""
    return "cuda" if torch.cuda.is_available() else "cpu"

def load_resources():
    """
    Loads training data and the best hyperparameters from the previous step.
    """
    print("--- Loading Resources ---")
    
    # Load Training Data
    if not os.path.exists("cleaned_data/X_clean.csv"):
        raise FileNotFoundError("Cleaned data not found. Run preprocessing first.")
        
    X = pd.read_csv("cleaned_data/X_clean.csv")
    y = pd.read_csv("cleaned_data/y_clean.csv")['target01']
    
    # Load Best Params
    param_path = "model_artifacts/best_params.json"
    if not os.path.exists(param_path):
        raise FileNotFoundError(f"'{param_path}' not found. Did Step 3 (Optimization) finish?")
        
    with open(param_path, "r") as f:
        best_params = json.load(f)
        
    # Inject runtime hardware configuration
    best_params['device'] = get_device_type()
    # Ensure standard objective is set
    best_params['objective'] = 'reg:squarederror'
    best_params['tree_method'] = 'hist'
    
    # LOGIC NOTE: 
    # Increase n_estimators for the final fit.
   
    best_params['n_estimators'] = 3000 
    
    print(f"Hyperparameters loaded. Training on device: {best_params['device'].upper()}")
    return X, y, best_params

def train_final_model(X, y, params):
    """
    Trains the XGBoost regressor on the complete dataset.
    """
    print(f"\nTraining final model on {len(X)} samples...")
    
    model = xgb.XGBRegressor(**params)
    model.fit(X, y)
    
    print("Model training complete.")
    
    # Save the actual model object for future reproducibility
    model.save_model(MODEL_ARTIFACT_PATH)
    print(f"Model artifact saved to: {MODEL_ARTIFACT_PATH}")
    
    return model

def generate_predictions(model, train_cols):
    """
    Loads evaluation data, aligns features, and generates predictions.
    
    Args:
        model: Trained XGBoost model.
        train_cols: List of column names from the training set to ensure alignment.
    """
    print(f"\nLoading evaluation data from: {EVAL_INPUT_FILE}")
    
    if not os.path.exists(EVAL_INPUT_FILE):
        raise FileNotFoundError(f"Evaluation file '{EVAL_INPUT_FILE}' not found.")
        
    X_eval = pd.read_csv(EVAL_INPUT_FILE)
    
    # DATA INTEGRITY CHECK:
    missing_cols = set(train_cols) - set(X_eval.columns)
    if missing_cols:
        print(f"Warning: filling {len(missing_cols)} missing columns with 0.")
        for c in missing_cols:
            X_eval[c] = 0
            
    # Filter columns to match training data
    X_eval = X_eval[train_cols]
    
    print(f"Generating predictions for {len(X_eval)} rows...")
    preds = model.predict(X_eval)
    
    return preds


# MAIN EXECUTION LOOP

if __name__ == "__main__":
    print("--- [STEP 4] FINAL INFERENCE (TARGET 01) ---")
    
    try:
        # 1. Setup
        X, y, best_params = load_resources()
        
        # 2. Train
        model = train_final_model(X, y, best_params)
        
        # 3. Predict
        predictions = generate_predictions(model, X.columns)
        
        # 4. Save Submission
        submission = pd.DataFrame(predictions, columns=['target01'])
        submission.to_csv(SUBMISSION_OUTPUT_FILE, index=False)
        
        print(f"\n SUCCESS: Submission saved to '{SUBMISSION_OUTPUT_FILE}'")
        print(f"   Shape: {submission.shape}")
        
    except Exception as e:
        print(f"\n CRITICAL ERROR: {e}")