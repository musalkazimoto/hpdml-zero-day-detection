"""
Fix Reward System - Prevent "Always Predict Normal" behavior
"""

import numpy as np

class FixedRewardCalculator:
    def __init__(self):
        self.reward_map = {
            'zero_day_correct': 3.0,
            'known_attack_correct': 2.0,  # Increased reward for attack detection
            'normal_correct': 1.0,
            'false_negative': -3.0,  # Severe penalty for missing attacks
            'false_positive': -1.0,
            'missed_attack_penalty': -2.0  # Additional penalty for attack misclassification
        }
    
    def compute_reward(self, action: int, true_label: int) -> float:
        """
        Fixed reward system that strongly penalizes missing attacks
        """
        # Convert string labels if needed
        if isinstance(true_label, (str, np.str_)):
            true_label = self._convert_string_label(true_label)
        
        # Strong rewards for correct attack detection
        if action == true_label:
            if action == 2:  # Zero-Day
                return self.reward_map['zero_day_correct']
            elif action == 1:  # Known Attack
                return self.reward_map['known_attack_correct']
            else:  # Normal
                return self.reward_map['normal_correct']
        
        # Severe penalties for missing attacks
        elif true_label in [1, 2] and action == 0:  # False Negative - MISSED ATTACK!
            return self.reward_map['false_negative']
        
        # Penalty for false alarms
        elif true_label == 0 and action in [1, 2]:  # False Positive
            return self.reward_map['false_positive']
        
        # Penalty for misclassifying attack types
        else:
            return self.reward_map['missed_attack_penalty']
    
    def _convert_string_label(self, label: str) -> int:
        label_str = str(label).upper()
        if label_str == 'BENIGN':
            return 0
        elif label_str in ['HEARTBLEED', 'WEB_ATTACK', 'INFILTRATION']:
            return 2
        else:
            return 1

# Test the fixed reward system
def test_reward_system():
    calculator = FixedRewardCalculator()
    
    test_cases = [
        (0, 0, "Normal correct"),      # Should be +1.0
        (1, 1, "Known Attack correct"), # Should be +2.0  
        (1, 0, "False Positive"),      # Should be -1.0
        (0, 1, "False Negative"),      # Should be -3.0 (SEVERE)
        (0, 2, "Missed Zero-Day"),     # Should be -3.0 (SEVERE)
        (2, 1, "Attack misclass")      # Should be -2.0
    ]
    
    print("🧪 Testing Fixed Reward System:")
    print("=" * 50)
    for action, true_label, description in test_cases:
        reward = calculator.compute_reward(action, true_label)
        print(f"   {description:.<30} {reward:>6.1f}")

if __name__ == "__main__":
    test_reward_system()