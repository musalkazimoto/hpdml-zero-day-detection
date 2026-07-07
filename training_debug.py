"""
HPDML Training Debug - Find why model only predicts Normal
"""

import torch
import numpy as np

def debug_training_issue():
    print("🔍 DEBUGGING 'ALWAYS NORMAL' PREDICTION ISSUE")
    print("=" * 60)
    
    # Test cases that should trigger attack detection
    test_scenarios = [
        ("High DDoS traffic", "Should predict Known Attack"),
        ("PortScan pattern", "Should predict Known Attack"), 
        ("Zero-day signature", "Should predict Zero-Day"),
        ("Normal traffic", "Should predict Normal")
    ]
    
    print("\n🎯 EXPECTED BEHAVIOR:")
    for scenario, expectation in test_scenarios:
        print(f"   {scenario:.<30} {expectation}")
    
    print("\n🔧 POTENTIAL ISSUES:")
    issues = [
        "1. Class imbalance causing bias toward Normal",
        "2. Reward not being applied correctly during training", 
        "3. Q-network not learning attack patterns",
        "4. Feature extraction missing attack signatures",
        "5. Exploration rate too high (always random)"
    ]
    
    for issue in issues:
        print(f"   {issue}")
    
    print("\n💡 QUICK FIXES TO TRY:")
    fixes = [
        "A. Add class weights: Normal=1.0, Known Attack=3.0, Zero-Day=5.0",
        "B. Increase batch size to see more attack samples",
        "C. Add attack-focused data augmentation", 
        "D. Monitor Q-values during training to see if attacks get low scores",
        "E. Test with simpler model first"
    ]
    
    for fix in fixes:
        print(f"   {fix}")

def test_class_weights():
    """Test if class weighting would help"""
    print("\n📊 CLASS DISTRIBUTION ANALYSIS:")
    
    # Your validation distribution
    normal_samples = 8317
    attack_samples = 1665  
    zero_day_samples = 0
    
    total = normal_samples + attack_samples + zero_day_samples
    
    print(f"   Normal: {normal_samples} ({normal_samples/total*100:.1f}%)")
    print(f"   Known Attacks: {attack_samples} ({attack_samples/total*100:.1f}%)")
    print(f"   Zero-Day: {zero_day_samples} ({zero_day_samples/total*100:.1f}%)")
    
    # Suggested class weights (inverse frequency)
    normal_weight = 1.0
    attack_weight = normal_samples / attack_samples if attack_samples > 0 else 1.0
    zero_day_weight = 10.0  # High priority
    
    print(f"\n🎯 SUGGESTED CLASS WEIGHTS:")
    print(f"   Normal: {normal_weight:.1f}")
    print(f"   Known Attacks: {attack_weight:.1f}") 
    print(f"   Zero-Day: {zero_day_weight:.1f}")

if __name__ == "__main__":
    debug_training_issue()
    test_class_weights()