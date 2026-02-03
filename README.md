Execution Order:
1. python 01_eda_and_cleaning.py   (Generates cleaned_data/)
2. python 03_optimization.py       (Generates best_params.json)
3. python 04_inference.py          (Generates EVAL_target01_21.csv)
4. python 05_target02_discovery.py (Prints the formulas found)
5. python framework_21.py          (Runs the final solution for Target 02)

Requirements:
- pandas
- xgboost
- optuna
- sklearn
- matplotlib
