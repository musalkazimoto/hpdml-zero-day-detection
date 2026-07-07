# check_classes.py
import pandas as pd
from collections import Counter

def check_class_distribution():
    print("CHECKING CLASS DISTRIBUTION ACROSS DATASETS")
    print("="*70)
    
    # Check original transformed data
    print("1. Original Transformed Data:")
    try:
        original = pd.read_csv('transformed_cicids2017_fixed.csv')
        orig_counts = Counter(original['Label'])
        print(f"   Total classes: {len(orig_counts)}")
        for cls, count in sorted(orig_counts.items()):
            print(f"   {cls:<25}: {count:>8,}")
    except:
        print("   ❌ Could not load transformed data")
    
    print("\n2. Training Set (before SMOTE):")
    try:
        train = pd.read_csv('train_dataset.csv')
        train_counts = Counter(train['Label'])
        print(f"   Total classes: {len(train_counts)}")
        for cls, count in sorted(train_counts.items()):
            print(f"   {cls:<25}: {count:>8,}")
    except:
        print("   ❌ Could not load training data")
    
    print("\n3. Balanced Training Set:")
    try:
        balanced = pd.read_csv('EMERGENCY_train_balanced.csv')
        balanced_counts = Counter(balanced['Label'])
        print(f"   Total classes: {len(balanced_counts)}")
        for cls, count in sorted(balanced_counts.items()):
            print(f"   {cls:<25}: {count:>8,}")
    except:
        print("   ❌ Could not load balanced data")

if __name__ == "__main__":
    check_class_distribution()