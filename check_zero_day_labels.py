import pandas as pd
import sys

cleaned_file = "/mnt/g/HPDML/zero-day-research/cleaned_cicids2017.csv"
LABEL_COL = " Label"
chunk_size = 50000

print("Searching for zero-day attack labels in cleaned dataset...")
print("This will take several minutes. Please wait...\n")

found_labels = set()
total_rows = 0
chunk_count = 0

try:
    for chunk in pd.read_csv(cleaned_file, chunksize=chunk_size, low_memory=False, engine='python'):
        chunk_count += 1
        rows_in_chunk = len(chunk)
        total_rows += rows_in_chunk
        
        # Get unique labels in this chunk
        unique_labels = chunk[LABEL_COL].unique()
        for label in unique_labels:
            found_labels.add(label)
        
        # Progress report every 5 chunks
        if chunk_count % 5 == 0:
            print(f"   Processed {total_rows:,} rows... Found {len(found_labels)} unique labels so far")
            
except Exception as e:
    print(f"Error: {e}")
    print(f"Processed {total_rows:,} rows before error")

print(f"\n" + "=" * 60)
print(f"Total rows processed: {total_rows:,}")
print(f"Total unique labels found: {len(found_labels)}")
print("=" * 60)

print("\nAll unique labels in cleaned dataset:")
for label in sorted(found_labels):
    print(f"   {repr(label)}")