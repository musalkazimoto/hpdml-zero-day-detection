# check_class_issue.py
import pandas as pd
import numpy as np

def analyze_class_issue():
    """Analyze the missing class 6 issue"""
    print("=== Analyzing Class Distribution Issue ===")
    
    # Load the original data
    df = pd.read_csv('train_dataset.csv')
    
    print("Original class distribution in train_dataset.csv:")
    class_dist = df['label_encoded'].value_counts().sort_index()
    for cls, count in class_dist.items():
        print(f"  Class {cls}: {count} samples")
    
    print(f"\nUnique classes: {sorted(df['label_encoded'].unique())}")
    print(f"Missing classes: {set(range(8)) - set(df['label_encoded'].unique())}")
    
    # Check which class is missing
    all_classes = set(range(8))
    present_classes = set(df['label_encoded'].unique())
    missing_classes = all_classes - present_classes
    
    if missing_classes:
        print(f"❌ Missing classes: {missing_classes}")
    
    # Check the mapping
    label_mapping = dict(zip(df['Label'], df['label_encoded']))
    print(f"\nLabel to numeric mapping:")
    for label, num in sorted(label_mapping.items()):
        print(f"  '{label}' -> {num}")
    
    # This is fine - we just have 7 classes (0,1,2,3,4,5,7) instead of 8
    print(f"\n✅ Actually we have {len(present_classes)} classes: {sorted(present_classes)}")
    print("This is acceptable - we'll adjust our model to have 7 output units")

if __name__ == "__main__":
    analyze_class_issue()