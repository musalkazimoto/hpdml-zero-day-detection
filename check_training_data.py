# check_training_data.py
import pandas as pd
import numpy as np
import os

def check_training_files():
    """Check the training dataset files"""
    print("=== Training Dataset Analysis ===")
    
    # Check the original training CSV
    if os.path.exists('train_dataset.csv'):
        df = pd.read_csv('train_dataset.csv')
        print(f"train_dataset.csv: {df.shape}")
        print("Columns:", list(df.columns))
        print("First 2 rows:")
        print(df.head(2))
        print("\nData types:")
        print(df.dtypes)
    
    # Check if we have the label column with different name
    print("\n=== Looking for Label Column ===")
    label_candidates = []
    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['label', 'class', 'target', 'attack', 'category']):
            label_candidates.append(col)
    
    if label_candidates:
        print(f"Possible label columns: {label_candidates}")
        for col in label_candidates:
            print(f"{col}: {df[col].nunique()} unique values")
            print(f"Sample values: {df[col].unique()[:10]}")
    else:
        print("No obvious label columns found")

if __name__ == "__main__":
    check_training_files()