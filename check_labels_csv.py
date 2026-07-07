import csv

cleaned_file = "/mnt/g/HPDML/zero-day-research/cleaned_cicids2017.csv"

print("Searching for zero-day attack labels using csv module...")
print("This will take a few minutes...\n")

found_labels = set()
total_rows = 0

with open(cleaned_file, 'r', encoding='utf-8', errors='ignore') as f:
    reader = csv.DictReader(f)
    
    # Find the label column
    if ' Label' in reader.fieldnames:
        label_col = ' Label'
    elif 'Label' in reader.fieldnames:
        label_col = 'Label'
    else:
        label_col = reader.fieldnames[-1]
    
    print(f"Label column found: '{label_col}'")
    print(f"Total columns: {len(reader.fieldnames)}")
    print()
    
    for row in reader:
        label = row.get(label_col, '')
        if label:
            found_labels.add(label)
        total_rows += 1
        
        if total_rows % 200000 == 0:
            print(f"   Processed {total_rows:,} rows... Found {len(found_labels)} unique labels")

print(f"\n" + "=" * 60)
print(f"Total rows processed: {total_rows:,}")
print(f"Total unique labels found: {len(found_labels)}")
print("=" * 60)

print("\nAll unique labels in cleaned dataset:")
for label in sorted(found_labels):
    print(f"   {repr(label)}")