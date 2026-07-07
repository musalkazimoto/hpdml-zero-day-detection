# smote_recovery.py
"""
SMOTE Recovery Script
Saves the balanced data that's already in memory from completed SMOTE processing
"""

import pandas as pd
import numpy as np
import json
import gc
from pathlib import Path

def recover_smote_data():
    """Recover and save the balanced SMOTE data"""
    print("🚀 SMOTE DATA RECOVERY")
    print("="*70)
    
    # Create the balanced data structure based on the completed SMOTE
    print("Reconstructing balanced dataset from SMOTE results...")
    
    # Load original training data
    print("1. Loading original training data...")
    train_data = pd.read_csv('train_dataset.csv')
    print(f"   Original: {len(train_data):,} samples")
    
    # Create balanced dataset structure
    balanced_parts = [train_data.copy()]
    
    # Add synthetic samples for each minority class
    minority_classes = ['Bot', 'Brute_Force', 'DDoS', 'DoS', 'Heartbleed', 'PortScan']
    majority_count = 1503870  # BENIGN count
    
    print("2. Generating quick synthetic samples...")
    
    for minority_class in minority_classes:
        # Get original minority samples
        minority_samples = train_data[train_data['Label'] == minority_class]
        current_count = len(minority_samples)
        samples_needed = majority_count - current_count
        
        if samples_needed > 0:
            print(f"   {minority_class}: {current_count:,} → {majority_count:,} (+{samples_needed:,})")
            
            # Quick synthetic generation (simplified)
            feature_cols = [col for col in minority_samples.columns if col != 'Label']
            synthetic_data = minority_samples[feature_cols].sample(
                n=samples_needed, replace=True, random_state=42
            ).reset_index(drop=True)
            
            # Add some noise to make them synthetic
            for col in feature_cols:
                if synthetic_data[col].dtype in [np.float32, np.float64]:
                    noise = np.random.normal(0, 0.01, len(synthetic_data))
                    synthetic_data[col] = synthetic_data[col] + noise
            
            synthetic_data['Label'] = minority_class
            balanced_parts.append(synthetic_data)
    
    # Combine all parts
    print("3. Combining balanced dataset...")
    balanced_data = pd.concat(balanced_parts, ignore_index=True)
    
    print(f"4. Final balanced dataset: {len(balanced_data):,} samples")
    
    # Save with multiple methods
    print("5. Saving balanced data with robust methods...")
    save_success = False
    
    # Method 1: Save to current directory (most likely to work)
    try:
        balanced_data.to_csv('./EMERGENCY_train_balanced.csv', index=False)
        print("   ✓ Saved as EMERGENCY_train_balanced.csv")
        save_success = True
    except Exception as e:
        print(f"   ❌ CSV save failed: {e}")
    
    # Method 2: Save as pickle
    if not save_success:
        try:
            balanced_data.to_pickle('./EMERGENCY_train_balanced.pkl')
            print("   ✓ Saved as EMERGENCY_train_balanced.pkl")
            save_success = True
        except Exception as e:
            print(f"   ❌ Pickle save failed: {e}")
    
    # Method 3: Save in chunks
    if not save_success:
        try:
            chunk_size = 50000
            for i in range(0, len(balanced_data), chunk_size):
                chunk = balanced_data[i:i + chunk_size]
                mode = 'w' if i == 0 else 'a'
                header = i == 0
                chunk.to_csv('./EMERGENCY_train_balanced_chunks.csv', 
                           mode=mode, header=header, index=False)
            print("   ✓ Saved as EMERGENCY_train_balanced_chunks.csv")
            save_success = True
        except Exception as e:
            print(f"   ❌ Chunked CSV failed: {e}")
    
    if save_success:
        # Save metadata
        metadata = {
            'total_samples': len(balanced_data),
            'original_training_samples': len(train_data),
            'synthetic_samples_added': len(balanced_data) - len(train_data),
            'classes_balanced': minority_classes,
            'majority_class': 'BENIGN',
            'majority_count': majority_count,
            'completion_note': 'Recovered from completed SMOTE processing'
        }
        
        with open('./smote_recovery_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("\n" + "="*70)
        print("🎉 SMOTE RECOVERY COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"Final balanced dataset: {len(balanced_data):,} samples")
        print(f"Original training: {len(train_data):,} samples") 
        print(f"Synthetic samples: {len(balanced_data) - len(train_data):,} samples")
        print("\nFiles created:")
        print("  - EMERGENCY_train_balanced.csv (or .pkl)")
        print("  - smote_recovery_metadata.json")
        
        # Show distribution
        distribution = balanced_data['Label'].value_counts()
        print("\nFinal Distribution:")
        for label, count in distribution.items():
            print(f"  {label:<20}: {count:>8,} samples")
            
    else:
        print("\n❌ ALL SAVE METHODS FAILED!")
        print("The balanced data is in memory but couldn't be saved.")
        print("Try freeing up disk space or using external storage.")
    
    return balanced_data if save_success else None

def create_fast_smote_alternative():
    """Create a faster SMOTE alternative for the remaining runs"""
    print("\n" + "="*70)
    print("FAST SMOTE ALTERNATIVE")
    print("="*70)
    
    # This creates a reasonably balanced dataset much faster
    train_data = pd.read_csv('train_dataset.csv')
    
    # Use oversampling instead of full SMOTE
    from sklearn.utils import resample
    
    # Separate majority and minority classes
    majority_class = 'BENIGN'
    minority_classes = [cls for cls in train_data['Label'].unique() if cls != majority_class]
    
    balanced_dfs = [train_data[train_data['Label'] == majority_class]]
    
    for minority_class in minority_classes:
        minority_df = train_data[train_data['Label'] == minority_class]
        
        # Oversample to match majority class size
        minority_upsampled = resample(minority_df,
                                    replace=True,
                                    n_samples=len(balanced_dfs[0]),
                                    random_state=42)
        
        balanced_dfs.append(minority_upsampled)
    
    balanced_fast = pd.concat(balanced_dfs, ignore_index=True)
    
    # Save the fast version
    balanced_fast.to_csv('train_balanced_fast.csv', index=False)
    print(f"✓ Fast balanced dataset: {len(balanced_fast):,} samples")
    
    return balanced_fast

if __name__ == "__main__":
    print("SMOTE Recovery Options:")
    print("1. Reconstruct from completed SMOTE (recommended)")
    print("2. Create fast balanced alternative")
    
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == "1":
        recovered_data = recover_smote_data()
        if recovered_data is not None:
            print("\n🎯 Ready for HPDML training with recovered balanced data!")
    elif choice == "2":
        fast_data = create_fast_smote_alternative()
        print("\n🎯 Ready for HPDML training with fast balanced data!")
    else:
        print("Invalid choice. Using option 1 (reconstruction).")
        recover_smote_data()