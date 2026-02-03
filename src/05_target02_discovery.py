"""
Script: 05_logic_extraction.py

Description:
    This script performs 'Symbolic Regression' to reverse-engineer the data generation 
    process for Target 02.

    Methodology :
    1. Global Routing: Use Decision Trees to identify 'Switch' features that segment 
       the data into distinct behavioral regimes (Zones).
    2. Local Physics: Within each identified Zone, apply Linear Regression to extract 
       simple, human-readable formulas (y = mx + b).

    Key Finding:
    Previous analysis suggests 'feat_97' acts as a multi-stage switch. This script 
    formalizes that discovery and extracts the specific coefficients for the zones 
    defined by thresholds at 0.20, 0.50, and 0.70.

"""

import sys
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.linear_model import LinearRegression

# CONFIGURATION

DATA_PATH = "dataset_21.csv"
TARGET_PATH = "target_21.csv"
TARGET_COL = "target02"

def load_data():
    """Loads the dataset and isolates the White Box target."""
    try:
        df = pd.read_csv(DATA_PATH)
        targets = pd.read_csv(TARGET_PATH)
        y = targets[TARGET_COL]
        print(f"--- Data Loaded Successfully: {df.shape} ---")
        return df, y
    except FileNotFoundError:
        print(f"Error: Could not find '{DATA_PATH}' or '{TARGET_PATH}'.")
        sys.exit(1)

def identify_global_switch(df, y):
    """
    Uses a shallow Decision Tree to identify the primary feature governing the data.
    """
    print("\n--- STEP 1: GLOBAL SWITCH IDENTIFICATION ---")
    
    tree = DecisionTreeRegressor(max_depth=2, random_state=42)
    tree.fit(df, y)

    # Extract the feature with the highest importance (Gini importance)
    importances = pd.Series(tree.feature_importances_, index=df.columns)
    top_feature = importances.idxmax()
    
    # The first threshold of the root node
    threshold = tree.tree_.threshold[0]
    
    print(f"Dominant Control Feature Identified: '{top_feature}'")
    print(f"Primary Cut-off Threshold: {threshold:.2f}")
    
    return top_feature, threshold

def recursive_deep_scan(df, y, feature_name, primary_threshold):
    """
    Investigates the upper range of the switch feature to find secondary thresholds.
    """
    print(f"\n--- STEP 2: FINE-GRAINED ZONE ANALYSIS (> {primary_threshold:.2f}) ---")

    # Isolate data above the first cut-off 
    mask_upper = df[feature_name] > primary_threshold
    X_upper = df[mask_upper]
    y_upper = y[mask_upper]

    # Fit a secondary tree to find sub-zones
    tree_deep = DecisionTreeRegressor(max_depth=2, random_state=42)
    tree_deep.fit(X_upper, y_upper)

    print(f"Logic Structure for {feature_name} > {primary_threshold:.2f}:")
    print(export_text(tree_deep, feature_names=list(df.columns)))
    

def extract_linear_logic(X_subset, y_subset, zone_name):
    """
    Fits a sparse Linear Regression model to a specific data zone.
    """
    if len(X_subset) == 0:
        print(f"Warning: {zone_name} is empty.")
        return

    # 1. Feature Selection (Pearson Correlation)
    corrs = X_subset.corrwith(y_subset).abs().sort_values(ascending=False)
    top_drivers = corrs.head(3).index.tolist()
    
    # 2. Fit Linear Regression (OLS)
    lr = LinearRegression()
    lr.fit(X_subset[top_drivers], y_subset)
    
    # 3. Format the Mathematical Formula
    terms = [f"({coef:+.4f} * {name})" for coef, name in zip(lr.coef_, top_drivers)]
    formula = " ".join(terms) + f" {lr.intercept_:+.4f}"
    
    print(f"\n>>> {zone_name} (Samples: {len(X_subset)})")
    print(f"    Drivers: {top_drivers}")
    print(f"    Formula: y = {formula}")


# MAIN EXECUTION FLOW

if __name__ == "__main__":
    print("--- [PART 2] SYMBOLIC REGRESSION & DISCOVERY ---")
    
    # 1. Load
    df, y = load_data()
    
    # 2. Identify Switch
    switch_feat, thresh_1 = identify_global_switch(df, y)
    
    # 3. Verify Complexity
    recursive_deep_scan(df, y, switch_feat, thresh_1)
    
    # 4. Extract Formulas per Zone
    print("\n--- STEP 3: EXTRACTING CLEAN FORMULAS ---")
    
    # Based on the tree analysis, hardcode the masks for the 4 distinct logic zones
    # This transforms the tree's logic into actionable filter masks.
    
    # Zone 1: The "Off" state or baseline
    mask_z1 = df[switch_feat] <= 0.20
    
    # Zone 2A: Low-Mid Range
    mask_z2a = (df[switch_feat] > 0.20) & (df[switch_feat] <= 0.50)
    
    # Zone 2B: High-Mid Range
    mask_z2b = (df[switch_feat] > 0.50) & (df[switch_feat] <= 0.70)
    
    # Zone 3: High Range / Saturation
    mask_z3 = df[switch_feat] > 0.70

    # Run extraction
    extract_linear_logic(df[mask_z1], y[mask_z1], "ZONE 1 (<= 0.20)")
    extract_linear_logic(df[mask_z2a], y[mask_z2a], "ZONE 2A (0.20 - 0.50)")
    extract_linear_logic(df[mask_z2b], y[mask_z2b], "ZONE 2B (0.50 - 0.70)")
    extract_linear_logic(df[mask_z3], y[mask_z3], "ZONE 3 (> 0.70)")

    print("\n--- LOGIC EXTRACTION COMPLETE ---")