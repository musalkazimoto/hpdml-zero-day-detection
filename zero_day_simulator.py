"""
CIC-IDS-2017 Zero-Day Simulator and Data Split
Implements Section 3.2.2.4: Zero-Day Simulation and Data Split
Creates realistic zero-day attack testing scenario as described in dissertation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import json
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class ZeroDaySimulator:
    """
    Implements zero-day simulation and data split as described in Section 3.2.2.4
    Isolates Web Attacks and Infiltration as zero-day attacks never seen during training
    """
    
    def __init__(self, data_path: str = "transformed_cicids2017_fixed.csv"):
        self.data_path = Path(data_path)
        self.transformed_data = None
        self.zero_day_categories = [
            'Web_Attack_Brute_Force',
            'Web_Attack_XSS', 
            'Web_Attack_SQL_Injection',
            'Infiltration'
        ]
        
    def load_transformed_data(self) -> pd.DataFrame:
        """Load the transformed dataset for zero-day simulation"""
        print("="*70)
        print("ZERO-DAY SIMULATION AND DATA SPLIT")
        print("="*70)
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Transformed data not found at {self.data_path}")
        
        print("Loading transformed dataset...")
        self.transformed_data = pd.read_csv(self.data_path, low_memory=False)
        
        # Clean column names
        self.transformed_data.columns = self.transformed_data.columns.str.strip()
        
        print(f"✓ Loaded transformed dataset: {len(self.transformed_data):,} rows, {self.transformed_data.shape[1]} columns")
        
        return self.transformed_data
    
    def isolate_zero_day_attacks(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Completely set aside four types of attacks as zero-day attacks
        Web Attacks (Brute Force, SQL Injection, XSS) and Infiltration
        """
        print("\n" + "="*70)
        print("STEP 1: ISOLATING ZERO-DAY ATTACKS")
        print("="*70)
        
        if self.transformed_data is None:
            self.load_transformed_data()
        
        print("Isolating zero-day attacks (never seen during training)...")
        
        # Identify zero-day attacks
        zero_day_mask = self.transformed_data['Label'].isin(self.zero_day_categories)
        zero_day_data = self.transformed_data[zero_day_mask].copy()
        known_data = self.transformed_data[~zero_day_mask].copy()
        
        print("✓ Zero-day attacks isolated:")
        print(f"  Known attacks & normal traffic: {len(known_data):,} samples")
        print(f"  Zero-day attacks (held out): {len(zero_day_data):,} samples")
        
        # Display zero-day attack breakdown
        print("\nZero-Day Attack Breakdown:")
        for attack_type in self.zero_day_categories:
            count = len(zero_day_data[zero_day_data['Label'] == attack_type])
            percentage = (count / len(zero_day_data)) * 100
            print(f"  {attack_type:<25}: {count:>6,} samples ({percentage:6.1f}%)")
        
        # Display known data distribution
        known_distribution = known_data['Label'].value_counts()
        print(f"\nKnown Data Distribution ({len(known_distribution)} categories):")
        for label, count in known_distribution.items():
            percentage = (count / len(known_data)) * 100
            print(f"  {label:<25}: {count:>8,} samples ({percentage:6.2f}%)")
        
        return known_data, zero_day_data
    
    def split_known_data(self, known_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split known data into training, validation, and testing sets
        70% for training, 15% for validation, 15% for testing
        """
        print("\n" + "="*70)
        print("STEP 2: SPLITTING KNOWN DATA (70/15/15)")
        print("="*70)
        
        print("Splitting known data into training, validation, and test sets...")
        
        # First split: 70% training, 30% temporary (for validation + test)
        train_data, temp_data = train_test_split(
            known_data, 
            test_size=0.3, 
            random_state=42,
            stratify=known_data['Label']  # Maintain class distribution
        )
        
        # Second split: Split temporary data into validation and test (50/50 of 30% = 15% each)
        val_data, test_data_known = train_test_split(
            temp_data,
            test_size=0.5, 
            random_state=42,
            stratify=temp_data['Label']
        )
        
        print("✓ Known data split completed:")
        print(f"  Training set: {len(train_data):,} samples (70.0%)")
        print(f"  Validation set: {len(val_data):,} samples (15.0%)") 
        print(f"  Test set (known attacks): {len(test_data_known):,} samples (15.0%)")
        
        # Verify split percentages
        total_known = len(known_data)
        print(f"\nSplit Verification:")
        print(f"  Training: {len(train_data)/total_known*100:.1f}% ({len(train_data):,})")
        print(f"  Validation: {len(val_data)/total_known*100:.1f}% ({len(val_data):,})")
        print(f"  Test (known): {len(test_data_known)/total_known*100:.1f}% ({len(test_data_known):,})")
        
        return train_data, val_data, test_data_known
    
    def create_final_test_set(self, test_data_known: pd.DataFrame, zero_day_data: pd.DataFrame) -> pd.DataFrame:
        """
        Add held-out zero-day attacks into the test set
        Creates final test set with both known and zero-day attacks
        """
        print("\n" + "="*70)
        print("STEP 3: CREATING FINAL TEST SET WITH ZERO-DAY ATTACKS")
        print("="*70)
        
        print("Adding zero-day attacks to test set...")
        
        # Combine known test data with zero-day attacks
        final_test_data = pd.concat([test_data_known, zero_day_data], ignore_index=True)
        
        print("✓ Final test set created:")
        print(f"  Known attacks in test: {len(test_data_known):,} samples")
        print(f"  Zero-day attacks added: {len(zero_day_data):,} samples") 
        print(f"  Final test set total: {len(final_test_data):,} samples")
        
        # Display final test set composition
        test_composition = final_test_data['Label'].value_counts()
        print(f"\nFinal Test Set Composition:")
        
        # Separate known and zero-day attacks in display
        known_in_test = [label for label in test_composition.index if label not in self.zero_day_categories]
        zero_day_in_test = [label for label in test_composition.index if label in self.zero_day_categories]
        
        print("  Known Attacks in Test:")
        for label in known_in_test:
            count = test_composition[label]
            percentage = (count / len(final_test_data)) * 100
            print(f"    {label:<23}: {count:>6,} samples ({percentage:5.1f}%)")
        
        print("  Zero-Day Attacks in Test:")
        for label in zero_day_in_test:
            count = test_composition[label]
            percentage = (count / len(final_test_data)) * 100
            print(f"    {label:<23}: {count:>6,} samples ({percentage:5.1f}%)")
        
        return final_test_data
    
    def save_split_datasets(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame):
        """Save the final split datasets"""
        print("\n" + "="*70)
        print("STEP 4: SAVING FINAL DATASETS")
        print("="*70)
        
        print("Saving split datasets...")
        
        # Save each split
        train_data.to_csv('train_dataset.csv', index=False)
        val_data.to_csv('validation_dataset.csv', index=False) 
        test_data.to_csv('test_dataset.csv', index=False)
        
        print("✓ Datasets saved:")
        print(f"  train_dataset.csv: {len(train_data):,} samples")
        print(f"  validation_dataset.csv: {len(val_data):,} samples")
        print(f"  test_dataset.csv: {len(test_data):,} samples")
        
        # Calculate file sizes
        train_size = Path('train_dataset.csv').stat().st_size / (1024**3)
        val_size = Path('validation_dataset.csv').stat().st_size / (1024**3)
        test_size = Path('test_dataset.csv').stat().st_size / (1024**3)
        
        print(f"  File sizes: Train={train_size:.2f}GB, Val={val_size:.2f}GB, Test={test_size:.2f}GB")
    
    def generate_split_summary(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame):
        """Generate comprehensive split summary matching Table 3.3"""
        print("\n" + "="*70)
        print("FINAL SPLIT SUMMARY (Table 3.3)")
        print("="*70)
        
        total_samples = len(train_data) + len(val_data) + len(test_data)
        
        # Calculate percentages
        train_pct = (len(train_data) / total_samples) * 100
        val_pct = (len(val_data) / total_samples) * 100  
        test_pct = (len(test_data) / total_samples) * 100
        
        print(f"{'Split Type':<20} {'Samples':>12} {'Percentage':>12} {'Purpose':<30}")
        print("-" * 80)
        print(f"{'Training Set':<20} {len(train_data):>12,} {train_pct:>11.1f}%  {'Model Training':<30}")
        print(f"{'Validation Set':<20} {len(val_data):>12,} {val_pct:>11.1f}%  {'Hyperparameter Tuning':<30}")
        print(f"{'Testing Set':<20} {len(test_data):>12,} {test_pct:>11.1f}%  {'Final Evaluation':<30}")
        print("-" * 80)
        print(f"{'TOTAL':<20} {total_samples:>12,} {100:>11.1f}%")
        
        # Save summary to JSON for documentation
        summary = {
            'total_samples': total_samples,
            'training_set': {
                'samples': len(train_data),
                'percentage': train_pct,
                'purpose': 'Model Training'
            },
            'validation_set': {
                'samples': len(val_data), 
                'percentage': val_pct,
                'purpose': 'Hyperparameter Tuning'
            },
            'test_set': {
                'samples': len(test_data),
                'percentage': test_pct,
                'purpose': 'Final Evaluation'
            },
            'zero_day_attacks': self.zero_day_categories,
            'split_strategy': '70/15/15 with zero-day isolation'
        }
        
        with open('split_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Split summary saved to: split_summary.json")
    
    def implement_zero_day_simulation(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Implements complete zero-day simulation and data split pipeline
        Returns: train_data, val_data, test_data
        """
        print("IMPLEMENTING ZERO-DAY SIMULATION AND DATA SPLIT")
        print("Section 3.2.2.4: Zero-Day Simulation and Data Split")
        print("="*70)
        
        # Step 1: Load transformed data
        self.load_transformed_data()
        
        # Step 2: Isolate zero-day attacks
        known_data, zero_day_data = self.isolate_zero_day_attacks()
        
        # Step 3: Split known data (70/15/15)
        train_data, val_data, test_data_known = self.split_known_data(known_data)
        
        # Step 4: Create final test set with zero-day attacks
        test_data_final = self.create_final_test_set(test_data_known, zero_day_data)
        
        # Step 5: Save datasets
        self.save_split_datasets(train_data, val_data, test_data_final)
        
        # Step 6: Generate summary
        self.generate_split_summary(train_data, val_data, test_data_final)
        
        print(f"\n" + "="*70)
        print("ZERO-DAY SIMULATION COMPLETED SUCCESSFULLY")
        print("="*70)
        
        return train_data, val_data, test_data_final


def main():
    """Main execution function"""
    try:
        # Check if input file exists
        if not Path("transformed_cicids2017_fixed.csv").exists():
            print("❌ ERROR: Input file 'transformed_cicids2017_fixed.csv' not found!")
            print("Please make sure the file exists in the current directory")
            return None, None, None
        
        # Create zero-day simulator instance
        simulator = ZeroDaySimulator("transformed_cicids2017_fixed.csv")
        
        # Implement the complete zero-day simulation pipeline
        train_data, val_data, test_data = simulator.implement_zero_day_simulation()
        
        print("✓ Zero-day simulation completed successfully!")
        return train_data, val_data, test_data
        
    except Exception as e:
        print(f"❌ Error during zero-day simulation: {e}")
        return None, None, None


if __name__ == "__main__":
    # Execute the main function when script is run directly
    train_data, val_data, test_data = main()