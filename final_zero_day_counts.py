import pandas as pd
import os

# Paths
dataset_path = "/mnt/g/HPDML/CIC-IDS-2017"
webattacks_file = os.path.join(dataset_path, "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
infiltration_file = os.path.join(dataset_path, "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")
cleaned_file = "/mnt/g/HPDML/zero-day-research/cleaned_cicids2017.csv"

LABEL_COL = ' Label'

# Raw file labels (with en dash)
RAW_BRUTE = 'Web Attack – Brute Force'
RAW_SQL = 'Web Attack – Sql Injection'
RAW_XSS = 'Web Attack – XSS'
RAW_INF = 'Infiltration'

# Cleaned file labels (with two spaces)
CLEANED_BRUTE = 'Web Attack  Brute Force'
CLEANED_SQL = 'Web Attack  Sql Injection'
CLEANED_XSS = 'Web Attack  XSS'
CLEANED_INF = 'Infiltration'

print("=" * 60)
print("FINAL ZERO-DAY CLASS SAMPLE COUNTS")
print("=" * 60)

# Load raw WebAttacks file
print("\n1. Loading raw WebAttacks file...")
df_web = pd.read_csv(webattacks_file, low_memory=False)
print(f"   Total rows: {len(df_web):,}")

# Load raw Infiltration file
print("\n2. Loading raw Infiltration file...")
df_inf = pd.read_csv(infiltration_file, low_memory=False)
print(f"   Total rows: {len(df_inf):,}")

# Count before cleaning
print("\n" + "=" * 60)
print("BEFORE CLEANING (Raw Data)")
print("=" * 60)

brute_before = len(df_web[df_web[LABEL_COL] == RAW_BRUTE])
sql_before = len(df_web[df_web[LABEL_COL] == RAW_SQL])
xss_before = len(df_web[df_web[LABEL_COL] == RAW_XSS])
inf_before = len(df_inf[df_inf[LABEL_COL] == RAW_INF])

print(f"Brute Force:   {brute_before:,}")
print(f"SQL Injection: {sql_before:,}")
print(f"XSS:           {xss_before:,}")
print(f"Infiltration:  {inf_before:,}")
print(f"\nTOTAL Zero-Day Samples (Before Cleaning): {brute_before + sql_before + xss_before + inf_before:,}")

# Count after cleaning using chunks with CORRECT cleaned labels
print("\n" + "=" * 60)
print("AFTER CLEANING (Processing in chunks)")
print("=" * 60)

brute_after = 0
sql_after = 0
xss_after = 0
inf_after = 0
total_rows = 0

chunk_size = 50000
print(f"Processing cleaned dataset in chunks of {chunk_size:,} rows...")

for i, chunk in enumerate(pd.read_csv(cleaned_file, chunksize=chunk_size, low_memory=False)):
    brute_after += len(chunk[chunk[LABEL_COL] == CLEANED_BRUTE])
    sql_after += len(chunk[chunk[LABEL_COL] == CLEANED_SQL])
    xss_after += len(chunk[chunk[LABEL_COL] == CLEANED_XSS])
    inf_after += len(chunk[chunk[LABEL_COL] == CLEANED_INF])
    total_rows += len(chunk)
    
    if (i + 1) % 10 == 0:
        print(f"   Processed {total_rows:,} rows...")

print(f"\nTotal rows processed: {total_rows:,}")

print(f"\nBrute Force:   {brute_after:,}")
print(f"SQL Injection: {sql_after:,}")
print(f"XSS:           {xss_after:,}")
print(f"Infiltration:  {inf_after:,}")
print(f"\nTOTAL Zero-Day Samples (After Cleaning): {brute_after + sql_after + xss_after + inf_after:,}")

# Summary table for manuscript
print("\n" + "=" * 60)
print("TABLE FOR MANUSCRIPT (Copy this into Section 3.2.4)")
print("=" * 60)
print("\n| Zero-Day Class | Before Cleaning | After Cleaning |")
print("|----------------|-----------------|----------------|")
print(f"| Brute Force    | {brute_before}             | {brute_after}             |")
print(f"| SQL Injection  | {sql_before}             | {sql_after}             |")
print(f"| XSS            | {xss_before}             | {xss_after}             |")
print(f"| Infiltration   | {inf_before}             | {inf_after}             |")