# inspect_hpdml_files.py
import os

def inspect_hpdml_files():
    """Inspect the contents of HPDML files to understand their structure"""
    print("=== Inspecting HPDML Files ===")
    
    hpdml_files = [
        'hpdml_core.py',
        'hpdml_trainer.py', 
        'experience_replay.py',
        'reward_calculator.py'
    ]
    
    for file in hpdml_files:
        if os.path.exists(file):
            print(f"\n📁 {file}:")
            try:
                with open(file, 'r') as f:
                    lines = f.readlines()
                    # Show first 10 lines to understand structure
                    for i, line in enumerate(lines[:15]):
                        if line.strip():  # Skip empty lines
                            print(f"  {i+1:2d}: {line.rstrip()}")
                    print(f"  ... (total {len(lines)} lines)")
            except Exception as e:
                print(f"  ❌ Error reading: {e}")
        else:
            print(f"\n❌ {file} - NOT FOUND")

if __name__ == "__main__":
    inspect_hpdml_files()