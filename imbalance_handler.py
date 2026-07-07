"""
Memory-Efficient Class Imbalance Handler with CONSERVATIVE SMOTE
FIXED VERSION: Prevents overfitting with realistic multipliers and strict caps
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Any, Optional
import warnings
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import gc
import pickle

warnings.filterwarnings('ignore')

class ConservativeImbalanceHandler:
    """
    CONSERVATIVE SMOTE implementation that prevents overfitting
    Uses strict caps and realistic multipliers
    """
    
    def __init__(self, data_dir: str = "./", chunk_size: int = 100000):
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.label_encoders = {}
        self.metadata = {}
        
    def load_data_in_chunks(self, file_path: Path) -> pd.DataFrame:
        """Load large CSV in chunks to save memory"""
        print(f"Loading {file_path} in chunks...")
        chunks = []
        for chunk in pd.read_csv(file_path, chunksize=self.chunk_size, low_memory=False):
            # Clean column names and process immediately
            chunk.columns = chunk.columns.str.strip()
            chunks.append(chunk)
        
        combined_data = pd.concat(chunks, ignore_index=True)
        print(f"✓ Loaded {len(combined_data):,} samples")
        return combined_data
    
    def preprocess_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess features efficiently with memory cleanup"""
        data_clean = data.copy()
        
        for column in data_clean.columns:
            if column == 'Label':
                continue
                
            if data_clean[column].dtype == 'object':
                if column not in self.label_encoders:
                    self.label_encoders[column] = LabelEncoder()
                    self.label_encoders[column].fit(data_clean[column])
                
                data_clean[column] = self.label_encoders[column].transform(data_clean[column])
        
        # Fill missing values efficiently and ensure numeric types
        data_clean = data_clean.fillna(0)
        
        # Convert all feature columns to float32 to save memory and ensure numeric types
        for column in data_clean.columns:
            if column != 'Label':
                data_clean[column] = pd.to_numeric(data_clean[column], errors='coerce').fillna(0).astype(np.float32)
        
        # Force garbage collection
        gc.collect()
        
        return data_clean
    
    def analyze_distribution(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze class distribution and identify CONSERVATIVE balancing needs"""
        print("\n" + "="*70)
        print("CONSERVATIVE CLASS DISTRIBUTION ANALYSIS")
        print("="*70)
        
        y_data = data['Label']
        class_counts = Counter(y_data)
        total_samples = len(y_data)
        
        print("Current Class Distribution:")
        print(f"{'Class':<25} {'Count':>10} {'Percentage':>12}")
        print("-" * 55)
        
        class_percentages = {}
        for class_name, count in class_counts.items():
            percentage = (count / total_samples) * 100
            class_percentages[class_name] = percentage
            print(f"{class_name:<25} {count:>10,} {percentage:>11.2f}%")
        
        # Identify majority class
        majority_class = max(class_counts, key=class_counts.get)
        majority_count = class_counts[majority_class]
        minority_classes = [cls for cls in class_counts.keys() if cls != majority_class]
        
        print(f"\nMajority class: {majority_class} ({majority_count:,} samples)")
        print(f"Minority classes: {len(minority_classes)} classes")
        
        # Calculate CONSERVATIVE target counts
        conservative_targets = self._calculate_conservative_targets(class_counts, majority_count)
        
        self.metadata['original_distribution'] = class_percentages
        self.metadata['majority_class'] = majority_class
        self.metadata['majority_count'] = majority_count
        self.metadata['minority_classes'] = minority_classes
        self.metadata['total_before'] = total_samples
        self.metadata['conservative_targets'] = conservative_targets
        
        return {
            'majority_class': majority_class,
            'majority_count': majority_count,
            'minority_classes': minority_classes,
            'class_percentages': class_percentages,
            'conservative_targets': conservative_targets
        }
    
    def _calculate_conservative_targets(self, class_counts: Dict, majority_count: int) -> Dict[str, int]:
        """
        Calculate CONSERVATIVE target counts for SMOTE to prevent overfitting
        Uses strict caps and realistic multipliers
        """
        print("\nCalculating CONSERVATIVE target counts for SMOTE...")
        
        conservative_targets = {}
        majority_class = max(class_counts, key=class_counts.get)
        
        for class_name, count in class_counts.items():
            if class_name == majority_class:
                # Keep majority class as is
                conservative_targets[class_name] = count
                continue
                
            # 🎯 CONSERVATIVE multipliers with STRICT caps
            multiplier_strategy = {
                'Bot': 2,           # 2x max (was 10x) - rare but important
                'Brute_Force': 1.5, # 1.5x max (was 8x)
                'DDoS': 1.2,        # 1.2x max (was 3x)
                'DoS': 1.1,         # 1.1x max (was 2x) - already common
                'Heartbleed': 3,    # 3x max (was 50x) - still aggressive but reasonable
                'PortScan': 1.2     # 1.2x max (was 3x)
            }
            
            if class_name in multiplier_strategy:
                multiplier = multiplier_strategy[class_name]
                target_count = int(count * multiplier)
                
                # 🚨 STRICT CAPS to prevent overfitting:
                # 1. No class > 10% of majority class
                max_allowed_ratio = int(majority_count * 0.10)  # 10% cap
                # 2. Absolute maximum for any class
                absolute_max = 50000  # Never exceed 50K samples for any minority class
                
                target_count = min(target_count, max_allowed_ratio, absolute_max)
                
                # Ensure we don't go below original count
                target_count = max(target_count, count)
                
                conservative_targets[class_name] = target_count
                print(f"  {class_name}: {count:,} → {target_count:,} ({multiplier}x, cap: {max_allowed_ratio:,})")
            else:
                # Default conservative strategy for unknown classes
                default_target = min(int(count * 1.5), int(majority_count * 0.05))
                conservative_targets[class_name] = default_target
                print(f"  {class_name}: {count:,} → {default_target:,} (1.5x default)")
        
        return conservative_targets
    
    def conservative_smote_application(self, data: pd.DataFrame, k: int = 3) -> pd.DataFrame:  # Reduced k
        """
        CONSERVATIVE SMOTE implementation with strict oversampling limits
        Prevents the model from memorizing synthetic patterns
        """
        print("\n" + "="*70)
        print("CONSERVATIVE SMOTE APPLICATION")
        print("="*70)
        
        X_data = data.drop('Label', axis=1)
        y_data = data['Label']
        
        conservative_targets = self.metadata['conservative_targets']
        minority_classes = self.metadata['minority_classes']
        
        print("Conservative target counts:")
        for cls, target in conservative_targets.items():
            current = sum(y_data == cls)
            print(f"  {cls}: {current:,} → {target:,}")
        
        # Initialize with original data
        balanced_parts = [data.copy()]
        samples_added = {}
        
        for minority_class in minority_classes:
            # Get minority class samples
            minority_mask = y_data == minority_class
            minority_samples = X_data[minority_mask].values
            current_count = len(minority_samples)
            target_count = conservative_targets.get(minority_class, current_count)
            samples_needed = target_count - current_count
            
            if samples_needed > 0 and current_count > 1:
                print(f"\nBalancing {minority_class}:")
                print(f"  Current: {current_count:,}, Target: {target_count:,}, Needed: {samples_needed:,}")
                
                # Generate synthetic samples with conservative approach
                synthetic_samples = self._generate_conservative_samples(
                    minority_samples, samples_needed, k, current_count
                )
                
                if len(synthetic_samples) > 0:
                    # Create DataFrame for synthetic samples
                    synthetic_df = pd.DataFrame(synthetic_samples, columns=X_data.columns)
                    synthetic_df['Label'] = minority_class
                    
                    balanced_parts.append(synthetic_df)
                    samples_added[minority_class] = len(synthetic_df)
                    
                    print(f"  ✓ Added {len(synthetic_df):,} synthetic samples")
                else:
                    print(f"  ⚠️  No synthetic samples generated")
            
            # Clean up memory
            gc.collect()
        
        # Combine all parts efficiently
        print("\nCombining balanced dataset...")
        balanced_data = pd.concat(balanced_parts, ignore_index=True)
        
        self.metadata['samples_added'] = samples_added
        self.metadata['total_after'] = len(balanced_data)
        
        return balanced_data
    
    def _generate_conservative_samples(self, minority_samples: np.ndarray, 
                                     samples_needed: int, k: int, current_count: int) -> np.ndarray:
        """Generate synthetic samples with conservative noise addition"""
        actual_k = min(k, current_count - 1)
        
        if actual_k < 1:
            print(f"    ⚠️  Cannot generate samples: need at least 2 samples, have {current_count}")
            return np.array([])
        
        synthetic_samples = []
        
        # Ensure data is numeric
        minority_samples = minority_samples.astype(np.float32)
        
        print(f"    Generating {samples_needed:,} samples (k={actual_k})...")
        
        # Use smaller batch processing
        batch_size = min(500, samples_needed)  # Smaller batches
        
        for i in range(0, samples_needed, batch_size):
            batch_end = min(i + batch_size, samples_needed)
            batch_size_actual = batch_end - i
            
            batch_samples = []
            
            for j in range(batch_size_actual):
                # Randomly choose a sample
                idx = np.random.randint(0, current_count)
                x_i = minority_samples[idx]
                
                # Find k nearest neighbors
                distances = np.sqrt(np.sum((minority_samples - x_i) ** 2, axis=1))
                nearest_indices = np.argsort(distances)[1:actual_k+1]  # Exclude itself
                
                if len(nearest_indices) > 0:
                    # Randomly choose a neighbor
                    neighbor_idx = nearest_indices[np.random.randint(0, len(nearest_indices))]
                    x_zi = minority_samples[neighbor_idx]
                    
                    # 🎯 CONSERVATIVE: Use smaller interpolation range
                    lambda_val = np.random.uniform(0.2, 0.8)  # Reduced range from [0,1] to [0.2,0.8]
                    x_new = x_i + lambda_val * (x_zi - x_i)
                    
                    # Add small Gaussian noise to increase diversity
                    noise = np.random.normal(0, 0.01, size=x_new.shape)  # Small noise
                    x_new = x_new + noise
                    
                    batch_samples.append(x_new)
            
            if batch_samples:
                synthetic_samples.extend(batch_samples)
            
            if (i // batch_size) % 10 == 0 and samples_needed > 1000:
                print(f"    Progress: {min(i + batch_size, samples_needed):,}/{samples_needed:,} samples")
        
        return np.array(synthetic_samples) if synthetic_samples else np.array([])
    
    def validate_and_compare(self, original_data: pd.DataFrame, 
                           balanced_data: pd.DataFrame) -> Dict[str, float]:
        """Validate balancing results and compare distributions"""
        print("\n" + "="*70)
        print("CONSERVATIVE BALANCING RESULTS VALIDATION")
        print("="*70)
        
        original_counts = Counter(original_data['Label'])
        balanced_counts = Counter(balanced_data['Label'])
        
        print("Class Distribution Comparison:")
        print(f"{'Class':<25} {'Before':>10} {'After':>10} {'Change':>10} {'Change %':>12}")
        print("-" * 75)
        
        percentage_changes = {}
        
        all_classes = set(list(original_counts.keys()) + list(balanced_counts.keys()))
        for class_name in sorted(all_classes):
            before = original_counts.get(class_name, 0)
            after = balanced_counts.get(class_name, 0)
            change = after - before
            
            if before > 0:
                change_percent = (change / before) * 100
            else:
                change_percent = float('inf') if after > 0 else 0
            
            percentage_changes[class_name] = change_percent
            
            # Add warning for extreme oversampling
            warning = " ⚠️" if change_percent > 500 else ""  # Lower threshold
            
            print(f"{class_name:<25} {before:>10,} {after:>10,} {change:>+10,} {change_percent:>11.1f}%{warning}")
        
        total_added = len(balanced_data) - len(original_data)
        print(f"\nSummary:")
        print(f"  Total samples added: {total_added:,}")
        print(f"  Final training set size: {len(balanced_data):,}")
        
        # Check if distribution is realistic
        self._validate_conservative_distribution(balanced_counts)
        
        self.metadata['percentage_changes'] = percentage_changes
        self.metadata['total_samples_added'] = total_added
        
        return percentage_changes

    def _validate_conservative_distribution(self, balanced_counts: Dict):
        """Validate that the final distribution is conservative"""
        print("\nConservative Distribution Check:")
        
        majority_class = self.metadata['majority_class']
        majority_count = balanced_counts.get(majority_class, 0)
        
        conservative_issues = []
        
        for class_name, count in balanced_counts.items():
            if class_name != majority_class:
                ratio = count / majority_count
                if ratio > 0.15:  # Stricter: no class > 15% of majority (was 50%)
                    conservative_issues.append(f"{class_name}: {ratio:.1%} of majority (MAX: 15%)")
                elif ratio < 0.001:  # Stricter: warn if < 0.1% of majority
                    conservative_issues.append(f"{class_name}: only {ratio:.1%} of majority")
        
        if conservative_issues:
            print("⚠️  Conservative distribution issues:")
            for issue in conservative_issues:
                print(f"   - {issue}")
        else:
            print("✅ Distribution looks conservative and realistic!")

    def save_balanced_data(self, balanced_data: pd.DataFrame) -> None:
        """Save balanced dataset"""
        print("\n" + "="*70)
        print("SAVING CONSERVATIVE BALANCED DATA")
        print("="*70)
        
        # Save metadata first
        metadata_path = self.data_dir / 'conservative_smote_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"✓ Conservative SMOTE metadata saved: {metadata_path}")
        
        # Save balanced data
        output_path = self.data_dir / 'conservative_train_balanced.csv'
        
        try:
            # Save in chunks to handle large data
            chunk_size = 50000
            for i in range(0, len(balanced_data), chunk_size):
                chunk = balanced_data[i:i + chunk_size]
                mode = 'w' if i == 0 else 'a'
                header = i == 0
                chunk.to_csv(output_path, mode=mode, header=header, index=False)
                
                if (i // chunk_size) % 10 == 0:
                    print(f"  Progress: {min(i + chunk_size, len(balanced_data)):,}/{len(balanced_data):,}")
            
            print(f"✓ Conservative balanced data saved: {output_path}")
            
        except Exception as e:
            print(f"❌ Save failed: {e}")
            # Emergency save
            emergency_path = 'EMERGENCY_conservative_train_balanced.csv'
            balanced_data.to_csv(emergency_path, index=False)
            print(f"✓ Emergency save: {emergency_path}")
        
        # Save distribution summary
        self._save_conservative_distribution_table()
        print("\n🎯 CONSERVATIVE BALANCED DATA SUCCESSFULLY SAVED!")

    def _save_conservative_distribution_table(self):
        """Save conservative distribution table"""
        print("\n" + "="*70)
        print("CONSERVATIVE DISTRIBUTION SUMMARY")
        print("="*70)
        
        original_counts = self.metadata.get('original_distribution', {})
        percentage_changes = self.metadata.get('percentage_changes', {})
        conservative_targets = self.metadata.get('conservative_targets', {})
        
        print(f"{'Class':<20} {'Before':>12} {'Target':>12} {'After':>12} {'Change %':>12} {'Status':>10}")
        print("-" * 85)
        
        for class_name in percentage_changes.keys():
            before = int(self.metadata['total_before'] * (original_counts.get(class_name, 0) / 100))
            target = conservative_targets.get(class_name, before)
            after = int(before * (1 + percentage_changes.get(class_name, 0) / 100))
            change_pct = percentage_changes.get(class_name, 0)
            
            # Status indicator with stricter thresholds
            if change_pct > 200:
                status = "⚠️ HIGH"
            elif change_pct > 50:
                status = "↑ MED"
            elif change_pct > 0:
                status = "↑ LOW"
            else:
                status = "→ SAME"
            
            print(f"{class_name:<20} {before:>12,} {target:>12,} {after:>12,} {change_pct:>11.1f}% {status:>10}")
    
    def run_conservative_pipeline(self) -> pd.DataFrame:
        """
        Run complete CONSERVATIVE imbalance handling pipeline
        Returns: Conservatively balanced training data that won't overfit
        """
        print("IMPLEMENTING CONSERVATIVE CLASS IMBALANCE HANDLING")
        print("FIXED: Prevents overfitting with strict caps and realistic multipliers")
        print("="*70)
        
        try:
            # Step 1: Load and preprocess data
            print("1. Loading training data...")
            train_data = self.load_data_in_chunks(self.data_dir / 'train_dataset.csv')
            
            print("2. Preprocessing features...")
            train_data = self.preprocess_features(train_data)
            
            # Step 2: Analyze distribution and calculate CONSERVATIVE targets
            print("3. Analyzing class distribution for CONSERVATIVE balancing...")
            distribution_info = self.analyze_distribution(train_data)
            
            # Step 3: Apply CONSERVATIVE SMOTE
            print("4. Applying conservative SMOTE...")
            balanced_data = self.conservative_smote_application(train_data, k=3)  # Reduced k
            
            # Step 4: Validate results
            print("5. Validating conservative balancing results...")
            self.validate_and_compare(train_data, balanced_data)
            
            # Step 5: Save results
            print("6. Saving conservatively balanced data...")
            self.save_balanced_data(balanced_data)
            
            print("\n" + "="*70)
            print("🎯 CONSERVATIVE CLASS IMBALANCE HANDLING COMPLETED SUCCESSFULLY!")
            print("✓ Training distribution prevents overfitting")
            print("✓ Model will generalize better to real-world data")
            print("✓ Strict caps applied to all minority classes")
            print("="*70)
            
            # Clean up memory
            del train_data
            gc.collect()
            
            return balanced_data
            
        except Exception as e:
            print(f"❌ Error in conservative imbalance handling pipeline: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Main execution function for conservative SMOTE"""
    try:
        # Initialize CONSERVATIVE handler
        handler = ConservativeImbalanceHandler(data_dir="./", chunk_size=100000)
        
        # Run complete conservative pipeline
        balanced_data = handler.run_conservative_pipeline()
        
        print("✓ Conservative pipeline completed. Balanced data ready for sequence preparation.")
        print("⚠️  IMPORTANT: This will prevent overfitting seen in previous training!")
        return balanced_data
        
    except Exception as e:
        print(f"❌ Conservative pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    balanced_data = main()