import os
import glob

def find_data_files():
    print("=== Searching for data files ===")
    
    # Common data file patterns
    patterns = [
        "*.csv",
        "*.pkl", 
        "*.parquet",
        "data/*",
        "datasets/*",
        "processed*/*",
        "output/*",
        "results/*"
    ]
    
    for pattern in patterns:
        files = glob.glob(pattern, recursive=True)
        if files:
            print(f"\n📁 {pattern}:")
            for f in files[:5]:  # Show first 5 files
                size = os.path.getsize(f) if os.path.exists(f) else 0
                print(f"   {f} ({size} bytes)")

def check_imbalance_handler():
    print("\n=== Checking imbalance_handler.py ===")
    try:
        with open('imbalance_handler.py', 'r') as f:
            content = f.read()
            if 'SMOTE' in content:
                print("✅ SMOTE found in imbalance_handler.py")
            if 'sampling_strategy' in content:
                print("✅ sampling_strategy found")
    except FileNotFoundError:
        print("❌ imbalance_handler.py not found")

if __name__ == "__main__":
    find_data_files()
    check_imbalance_handler()