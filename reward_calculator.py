"""
Reward Calculator - Separate Implementation  
Implements Equation (11) reward system from research
Algorithm 4 Lines 69-82: Reward Computation
"""

import numpy as np
from typing import Dict


class RewardCalculator:
    """
    Security-Optimized Reward System for HPDML
    Implements the reward structure from Equation (11)
    """
    
    def __init__(self, reward_config: Dict = None):
        self.reward_map = reward_config or {
            'zero_day_correct': +3.0,      # High reward for zero-day detection
            'known_attack_correct': +1.5,  # Moderate reward for known attacks
            'normal_correct': +1.0,        # Base reward for normal traffic
            'false_negative': -2.0,        # Severe penalty for missed attacks
            'false_positive': -1.0         # Moderate penalty for false alarms
        }
        
        # Action to category mapping
        self.action_to_category = {
            "Normal": "normal",
            "Known Attack": "known_attack", 
            "Zero-Day Candidate": "zero_day"
        }
    
    def compute_reward(self, action: int, true_label: int, 
                      action_names: Dict, label_mapping: Dict) -> float:
        """
        Compute reward based on classification outcome
        Args:
            action: Predicted action index (0, 1, 2)
            true_label: Ground truth label from dataset
            action_names: Mapping from index to action name
            label_mapping: Mapping from label values to categories
        Returns:
            Computed reward value
        """
        action_name = action_names.get(action, "Unknown")
        true_category = self._get_true_category(true_label, label_mapping)
        
        # Correct classification cases
        if self._is_correct_classification(action_name, true_category):
            if action_name == "Zero-Day Candidate" and true_category == "zero_day":
                return self.reward_map['zero_day_correct']
            elif action_name == "Known Attack" and true_category == "known_attack":
                return self.reward_map['known_attack_correct']
            elif action_name == "Normal" and true_category == "normal":
                return self.reward_map['normal_correct']
        
        # Incorrect classification - False Negative (missed attack)
        elif true_category in ["zero_day", "known_attack"] and action_name == "Normal":
            return self.reward_map['false_negative']
        
        # Incorrect classification - False Positive (wrong alarm)
        else:
            return self.reward_map['false_positive']
    
    def _get_true_category(self, label: int, label_mapping: Dict) -> str:
        """Convert numeric label to category name"""
        for category, labels in label_mapping.items():
            if label in labels:
                return category
        return "unknown"
    
    def _is_correct_classification(self, action: str, true_category: str) -> bool:
        """Check if classification is correct"""
        predicted_category = self.action_to_category.get(action)
        return predicted_category == true_category
    
    def get_reward_breakdown(self, action: int, true_label: int,
                           action_names: Dict, label_mapping: Dict) -> Dict:
        """
        Get detailed reward breakdown for analysis
        """
        action_name = action_names.get(action, "Unknown")
        true_category = self._get_true_category(true_label, label_mapping)
        reward = self.compute_reward(action, true_label, action_names, label_mapping)
        
        return {
            'action': action_name,
            'true_category': true_category,
            'reward': reward,
            'is_correct': self._is_correct_classification(action_name, true_category),
            'reward_type': self._get_reward_type(action_name, true_category, reward)
        }
    
    def _get_reward_type(self, action: str, true_category: str, reward: float) -> str:
        """Get human-readable reward type"""
        if reward > 0:
            if reward == self.reward_map['zero_day_correct']:
                return "zero_day_correct"
            elif reward == self.reward_map['known_attack_correct']:
                return "known_attack_correct"
            else:
                return "normal_correct"
        else:
            if reward == self.reward_map['false_negative']:
                return "false_negative"
            else:
                return "false_positive"
    
    def update_rewards(self, new_reward_map: Dict):
        """Update reward values dynamically"""
        self.reward_map.update(new_reward_map)
    
    def get_reward_stats(self, predictions: list, true_labels: list, 
                        action_names: Dict, label_mapping: Dict) -> Dict:
        """Compute reward statistics over a dataset"""
        rewards = []
        reward_types = []
        
        for pred, true_label in zip(predictions, true_labels):
            reward = self.compute_reward(pred, true_label, action_names, label_mapping)
            rewards.append(reward)
            
            action_name = action_names.get(pred, "Unknown")
            true_category = self._get_true_category(true_label, label_mapping)
            reward_types.append(self._get_reward_type(action_name, true_category, reward))
        
        return {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': min(rewards),
            'max_reward': max(rewards),
            'reward_distribution': {
                'zero_day_correct': reward_types.count('zero_day_correct'),
                'known_attack_correct': reward_types.count('known_attack_correct'),
                'normal_correct': reward_types.count('normal_correct'),
                'false_negative': reward_types.count('false_negative'),
                'false_positive': reward_types.count('false_positive')
            }
        }


# Example usage and testing
if __name__ == "__main__":
    print("Testing Reward Calculator...")
    
    # Test reward calculator
    calculator = RewardCalculator()
    
    # Define action names and label mapping
    action_names = {0: "Normal", 1: "Known Attack", 2: "Zero-Day Candidate"}
    label_mapping = {
        'normal': [0],
        'known_attack': [1, 2, 3],
        'zero_day': [4, 5]
    }
    
    # Test cases
    test_cases = [
        (2, 4, "Zero-Day correct"),      # Should be +3.0
        (1, 2, "Known Attack correct"),  # Should be +1.5
        (0, 0, "Normal correct"),        # Should be +1.0
        (0, 4, "False Negative"),        # Should be -2.0
        (2, 0, "False Positive")         # Should be -1.0
    ]
    
    for action, true_label, description in test_cases:
        reward = calculator.compute_reward(action, true_label, action_names, label_mapping)
        breakdown = calculator.get_reward_breakdown(action, true_label, action_names, label_mapping)
        print(f"{description}: Reward = {reward}, Breakdown = {breakdown}")
    
    print("Reward Calculator test completed successfully!")