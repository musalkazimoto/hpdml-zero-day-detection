# check_classes.py
import pandas as pd
import json

def check_class_details():
    """Check detailed class information"""
    print("=== Detailed Class Analysis ===")
    
    files_to_check = ['train_dataset.csv', 'test_dataset.csv', 'validation_dataset.csv']
    
    for file in files_to_check:
        if os.path.exists(file):
            print(f"\n--- {file} ---")
            df = pd.read_csv(file)
            if 'label' in df.columns:
                print(f"Total samples: {len(df)}")
                print("Class distribution:")
                class_dist = df['label'].value_counts().sort_index()
                for cls, count in class_dist.items():
                    percentage = (count / len(df)) * 100
                    print(f"  Class {cls}: {count:6d} samples ({percentage:5.1f}%)")
            else:
                print("No 'label' column found")

if __name__ == "__main__":
    check_class_details()