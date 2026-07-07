# save_recovery.py
import pandas as pd
import numpy as np
import pickle
import gc

def save_balanced_data_recovery():
    """Recovery script to save the balanced data"""
    print("RECOVERY: Saving balanced data...")
    
    # The balanced data should still be in memory or we can reconstruct
    try:
        # Try to load from memory dump or reconstruct
        balanced_data = pd.read_pickle('balanced_data_memory.pkl')
    except:
        print("No memory dump found. Need to reconstruct...")
        return
    
    print(f"Recovered balanced data: {len(balanced_data):,} samples")
    
    # Save in smaller chunks to avoid issues
    chunk_size = 50000
    output_file = 'train_balanced_recovered.csv'
    
    print(f"Saving to {output_file} in chunks...")
    for i in range(0, len(balanced_data), chunk_size):
        chunk = balanced_data[i:i + chunk_size]
        mode = 'w' if i == 0 else 'a'
        header = i == 0
        
        try:
            chunk.to_csv(output_file, mode=mode, header=header, index=False)
            print(f"Saved chunk {i//chunk_size + 1}: {i:,}-{i+chunk_size:,}")
        except Exception as e:
            print(f"Error saving chunk {i}: {e}")
            # Try alternative save method
            chunk.to_pickle(f'chunk_{i}.pkl')
    
    print("✓ Recovery completed!")

if __name__ == "__main__":
    save_balanced_data_recovery()