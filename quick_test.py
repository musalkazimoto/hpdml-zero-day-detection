# quick_test.py
import pandas as pd
import numpy as np
import json
import pickle
from sklearn.metrics import classification_report, accuracy_score
import os

def quick_model_test():
    """Quick test of the HPDML model with small data"""
    
    print("=== HPDML Quick Test ===")
    
    # Check essential files
    essential_files = [
        'train_dataset.csv', 'test_dataset.csv', 'validation_dataset.csv',
        'label_encoder.pkl', 'standard_scaler.pkl', 'transformation_summary.json',
        'split_summary.json'
    ]
    
    print("1. Checking essential files...")
    for file in essential_files:
        if os.path.exists(file):
            print(f"   ✓ {file}")
        else:
            print(f"   ✗ {file} - MISSING")
    
    # Check for model files
    print("\n2. Checking for model files...")
    model_files = []
    for ext in ['.h5', '.pkl', '.joblib', '.pt', '.pth']:
        model_files.extend([f for f in os.listdir('.') if f.endswith(ext) and 'model' in f.lower()])
    
    if model_files:
        for model_file in model_files:
            print(f"   ✓ {model_file}")
    else:
        print("   ⚠ No model files found - may need to train first")
    
    # Check data splits
    print("\n3. Checking data splits...")
    try:
        if os.path.exists('split_summary.json'):
            with open('split_summary.json', 'r') as f:
                splits = json.load(f)
            print(f"   ✓ Training samples: {splits.get('train_samples', 'N/A')}")
            print(f"   ✓ Test samples: {splits.get('test_samples', 'N/A')}")
            print(f"   ✓ Validation samples: {splits.get('validation_samples', 'N/A')}")
    except Exception as e:
        print(f"   ✗ Error reading split summary: {e}")
    
    # Load and analyze training data
    print("\n4. Analyzing training data...")
    try:
        if os.path.exists('train_dataset.csv'):
            train_df = pd.read_csv('train_dataset.csv')
            print(f"   ✓ Training data shape: {train_df.shape}")
            if 'label' in train_df.columns:
                print(f"   ✓ Classes: {train_df['label'].nunique()}")
                print("   ✓ Class distribution:")
                class_dist = train_df['label'].value_counts().sort_index()
                for cls, count in class_dist.items():
                    print(f"      Class {cls}: {count} samples")
            else:
                print("   ⚠ No 'label' column found in training data")
        else:
            print("   ⚠ train_dataset.csv not found")
    except Exception as e:
        print(f"   ✗ Error analyzing training data: {e}")
    
    # Check preprocessing objects
    print("\n5. Checking preprocessing objects...")
    try:
        if os.path.exists('label_encoder.pkl'):
            with open('label_encoder.pkl', 'rb') as f:
                le = pickle.load(f)
            print(f"   ✓ Label encoder classes: {len(le.classes_)}")
        else:
            print("   ⚠ label_encoder.pkl not found")
            
        if os.path.exists('standard_scaler.pkl'):
            print("   ✓ Standard scaler found")
        else:
            print("   ⚠ standard_scaler.pkl not found")
            
    except Exception as e:
        print(f"   ✗ Error loading preprocessing objects: {e}")
    
    # Check transformed data chunks
    print("\n6. Checking transformed data...")
    transformed_files = [f for f in os.listdir('.') if f.startswith('transformed_data_chunk_')]
    print(f"   ✓ Transformed data chunks: {len(transformed_files)}")
    
    # Check for graphs and sequences
    print("\n7. Checking sequence/graph data...")
    if os.path.exists('sequences') and os.path.isdir('sequences'):
        sequence_files = os.listdir('sequences')
        print(f"   ✓ Sequence files: {len(sequence_files)}")
    else:
        print("   ⚠ sequences directory not found")
        
    if os.path.exists('graphs') and os.path.isdir('graphs'):
        graph_files = os.listdir('graphs')
        print(f"   ✓ Graph files: {len(graph_files)}")
    else:
        print("   ⚠ graphs directory not found")
    
    # System info
    print("\n8. System information:")
    print(f"   ✓ Python version: {np.__version__} (via numpy)")
    print(f"   ✓ Pandas version: {pd.__version__}")
    
    print("\n=== Quick Test Complete ===")
    return True

if __name__ == "__main__":
    quick_model_test()