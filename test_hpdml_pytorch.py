# check_trainer_ready.py
import os
from pathlib import Path

def check_trainer_requirements():
    """Check if everything is ready to run the HPDML trainer"""
    print("=== HPDML Trainer Readiness Check ===")
    
    requirements = {
        'Data Files': [
            'train_dataset.csv',
            'test_dataset.csv',
            'validation_dataset.csv'
        ],
        'Sequence Files': [
            '/mnt/e/HPDML/zero-day-research/sequences/training_sequences_chunk_1.npy',
            '/mnt/e/HPDML/zero-day-research/sequences/training_labels_chunk_1_numeric.npy'
        ],
        'Graph Files': [
            '/mnt/e/HPDML/zero-day-research/graphs/training_graph_data.pkl'
        ],
        'HPDML Modules': [
            'hpdml_core.py',
            'hpdml_trainer.py',
            'experience_replay.py', 
            'reward_calculator.py'
        ]
    }
    
    all_ready = True
    
    for category, files in requirements.items():
        print(f"\n{category}:")
        for file in files:
            if os.path.exists(file):
                print(f"  ✅ {file}")
            else:
                print(f"  ❌ {file}")
                all_ready = False
    
    print("\n" + "="*50)
    if all_ready:
        print("🎉 ALL REQUIREMENTS MET!")
        print("🚀 You can now run: python hpdml_trainer.py")
    else:
        print("⚠️  Some requirements missing")
        print("💡 Please check the missing files above")
    
    return all_ready

if __name__ == "__main__":
    check_trainer_requirements()