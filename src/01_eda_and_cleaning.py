"""
Script: 01_eda_and_cleaning.py

Description:
    This script performs the initial Exploratory Data Analysis (EDA) and data preprocessing 
    required for the machine learning pipeline. It serves as the foundation for the 
    subsequent model selection and optimization steps.

Key Operations:
    1. Data Integrity: Verifies the dataset structure and checks for missing values.
    2. Distribution Analysis: Visualizes the target variable (target01) to inform model selection 
    3. Dimensionality Reduction
    4. Correlation Analysis: Assesses linear relationships 
    5. Artifact Generation: Saves the cleaned datasets for downstream consumption.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# CONFIGURATION
# Define paths for inputs and outputs to ensure project organization
RAW_DATA_PATH = "dataset_21.csv"
TARGET_DATA_PATH = "target_21.csv"
OUTPUT_DIR = "cleaned_data"
PLOT_DIR = "plots"

# Create necessary directories if they don't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def main():

    # 1. LOAD DATA
    print("--- [STEP 1] LOADING DATA ---")
    
    try:
        df = pd.read_csv(RAW_DATA_PATH)
        targets = pd.read_csv(TARGET_DATA_PATH)
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        return

    print(f"Original Feature Shape: {df.shape}")
    print(f"Target Shape: {targets.shape}")

  
    # 2. DATA INTEGRITY CHECKS
    print("\n--- [STEP 2] INTEGRITY CHECKS ---")

    # Check for Missing Values
    missing_count = df.isnull().sum().sum()
    print(f"Total Missing Values: {missing_count}")
    
    if missing_count > 0:
        print("Warning: Missing values detected. Imputation strategy required.")
    else:
        print("Pass: Dataset is complete (No imputation needed).")

    # Visualize Target Distribution 
    plt.figure(figsize=(10, 5))
    sns.histplot(targets['target01'], kde=True, color='blue')
    plt.title("Distribution of Target 01 (Regression Task)")
    plt.xlabel("Target Value")
    plt.ylabel("Frequency")
    
    plot_path = os.path.join(PLOT_DIR, "target01_distribution.png")
    plt.savefig(plot_path)
    print(f"Saved distribution plot to: {plot_path}")

   
    # 3. FEATURE CLEANING (NOISE REDUCTION)

    print("\n--- [STEP 3] FEATURE REDUCTION ---")

    #  Remove Constant Columns
    constant_cols = [col for col in df.columns if df[col].std() == 0]
    print(f"Constant Columns (Zero Variance): {len(constant_cols)}")
    
    if constant_cols:
        print(f"Dropping: {constant_cols}")
        df_clean = df.drop(columns=constant_cols)
    else:
        print("No constant columns found.")
        df_clean = df.copy()

    # Remove Duplicate Columns
    df_T = df_clean.T
    dup_cols = df_T.index[df_T.duplicated()].tolist()
    print(f"Duplicate Columns: {len(dup_cols)}")
    
    if dup_cols:
        print(f"Dropping duplicates: {dup_cols}")
        df_clean = df_clean.drop(columns=dup_cols)
    else:
        print("No duplicate columns found.")

    print(f"\nFinal Feature Shape after Cleaning: {df_clean.shape}")

    # 4. CORRELATION ANALYSIS
   
    print("\n--- [STEP 4] CORRELATION ANALYSIS ---")

    correlations = df_clean.corrwith(targets['target01']).sort_values(ascending=False)

    print("Top 5 Positively Correlated Features:")
    print(correlations.head(5))

    print("\nTop 5 Negatively Correlated Features:")
    print(correlations.tail(5))


   
    # 5. SAVE ARTIFACTS
    
    print("\n--- [STEP 5] SAVING CLEAN DATA ---")
    
    # Save the processed dataframes.
    x_save_path = os.path.join(OUTPUT_DIR, "X_clean.csv")
    y_save_path = os.path.join(OUTPUT_DIR, "y_clean.csv")
    
    df_clean.to_csv(x_save_path, index=False)
    targets.to_csv(y_save_path, index=False)
    
    print(f"Cleaned datasets saved to '{OUTPUT_DIR}/'.")

if __name__ == "__main__":
    main()