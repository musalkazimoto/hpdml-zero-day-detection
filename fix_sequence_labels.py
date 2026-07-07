# fix_sequence_labels.py
import numpy as np
import pickle
from pathlib import Path
import pandas as pd

def create_label_mapping():
    """Create mapping from string labels to numeric labels"""
    print("=== Creating Label Mapping ===")
    
    # Load your original training data to get the mapping
    df = pd.read_csv('train_dataset.csv')
    
    # Create mapping from Label to label_encoded
    label_mapping = dict(zip(df['Label'], df['label_encoded']))
    print("Label mapping:")
    for string_label, numeric_label in sorted(label_mapping.items()):
        print(f"  '{string_label}' -> {numeric_label}")
    
    return label_mapping

def convert_sequence_labels():
    """Convert sequence labels from string to numeric"""
    print("\n=== Converting Sequence Labels ===")
    
    sequences_dir = Path("/mnt/e/HPDML/zero-day-research/sequences")
    label_mapping = create_label_mapping()
    
    # Process all dataset types
    for dataset_type in ['training', 'validation', 'test']:
        print(f"\n--- Processing {dataset_type} labels ---")
        
        # Find all label files
        label_files = list(sequences_dir.glob(f"{dataset_type}_labels_chunk_*.npy"))
        print(f"Found {len(label_files)} label files")
        
        converted_count = 0
        for label_file in label_files[:3]:  # Process first 3 for testing
            print(f"  Converting {label_file.name}...")
            
            # Load string labels
            string_labels = np.load(label_file, allow_pickle=True)
            print(f"    Original labels: {np.unique(string_labels)}")
            
            # Convert to numeric
            numeric_labels = np.array([label_mapping.get(label, -1) for label in string_labels])
            
            # Check for unmapped labels
            unmapped = set(string_labels) - set(label_mapping.keys())
            if unmapped:
                print(f"    ⚠️  Unmapped labels: {unmapped}")
            
            print(f"    Converted labels: {np.unique(numeric_labels)}")
            
            # Save converted labels
            output_file = label_file.parent / f"{label_file.stem}_numeric.npy"
            np.save(output_file, numeric_labels)
            converted_count += 1
        
        print(f"  ✅ Converted {converted_count} files for {dataset_type}")

def test_converted_labels():
    """Test the converted numeric labels"""
    print("\n=== Testing Converted Labels ===")
    
    sequences_dir = Path("/mnt/e/HPDML/zero-day-research/sequences")
    
    # Load a converted file
    test_file = sequences_dir / "training_labels_chunk_1_numeric.npy"
    
    if test_file.exists():
        numeric_labels = np.load(test_file)
        unique_labels, counts = np.unique(numeric_labels, return_counts=True)
        
        print("Converted label distribution:")
        for label, count in zip(unique_labels, counts):
            print(f"  Class {label}: {count} samples")
        
        # Verify all labels are numeric and in expected range
        if all(isinstance(label, (int, np.integer)) for label in unique_labels):
            print("✅ All labels are numeric")
        else:
            print("❌ Some labels are still not numeric")
        
        if all(0 <= label <= 6 for label in unique_labels):
            print("✅ All labels in expected range (0-6)")
        else:
            print(f"❌ Labels outside expected range: {unique_labels}")
    else:
        print("❌ No converted labels found - run conversion first")

if __name__ == "__main__":
    convert_sequence_labels()
    test_converted_labels()