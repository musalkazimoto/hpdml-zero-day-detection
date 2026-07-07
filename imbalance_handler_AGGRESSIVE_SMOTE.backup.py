"""
Memory-Efficient Class Imbalance Handler with SMOTE
Implements Section 3.2.2.5: Addressing Class Imbalance
Single-file implementation with memory optimization for large datasets
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Any
import warnings
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import gc
import pickle

warnings.filterwarnings('ignore')

class MemoryEfficientImbalanceHandler:
    """
    Memory-efficient implementation of class imbalance handling with SMOTE
    Combines distribution analysis and SMOTE balancing in one optimized pipeline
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
        """Analyze class distribution and identify balancing needs"""
        print("\n" + "="*70)
        print("CLASS DISTRIBUTION ANALYSIS")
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
        
        self.metadata['original_distribution'] = class_percentages
        self.metadata['majority_class'] = majority_class
        self.metadata['majority_count'] = majority_count
        self.metadata['minority_classes'] = minority_classes
        self.metadata['total_before'] = total_samples
        
        return {
            'majority_class': majority_class,
            'majority_count': majority_count,
            'minority_classes': minority_classes,
            'class_percentages': class_percentages
        }
    
    def efficient_smote_application(self, data: pd.DataFrame, k: int = 5) -> pd.DataFrame:
        """
        Memory-efficient SMOTE implementation
        Generates synthetic samples only for minority classes
        """
        print("\n" + "="*70)
        print("MEMORY-EFFICIENT SMOTE APPLICATION")
        print("="*70)
        
        X_data = data.drop('Label', axis=1)
        y_data = data['Label']
        
        target_count = self.metadata['majority_count']
        minority_classes = self.metadata['minority_classes']
        
        print(f"Target count for all classes: {target_count:,}")
        
        # Initialize with original data (memory efficient)
        balanced_parts = [data.copy()]
        samples_added = {}
        
        for minority_class in minority_classes:
            # Get minority class samples
            minority_mask = y_data == minority_class
            minority_samples = X_data[minority_mask].values
            current_count = len(minority_samples)
            samples_needed = target_count - current_count
            
            if samples_needed > 0 and current_count > 1:
                print(f"\nBalancing {minority_class}:")
                print(f"  Current: {current_count:,}, Needed: {samples_needed:,}")
                
                # Generate synthetic samples in batches to save memory
                synthetic_samples = self._generate_synthetic_samples(
                    minority_samples, samples_needed, k, current_count
                )
                
                if len(synthetic_samples) > 0:
                    # Create DataFrame for synthetic samples
                    synthetic_df = pd.DataFrame(synthetic_samples, columns=X_data.columns)
                    synthetic_df['Label'] = minority_class
                    
                    balanced_parts.append(synthetic_df)
                    samples_added[minority_class] = len(synthetic_df)
                    
                    print(f"  ✓ Added {len(synthetic_df):,} synthetic samples")
            
            # Clean up memory
            gc.collect()
        
        # Combine all parts efficiently
        print("\nCombining balanced dataset...")
        balanced_data = pd.concat(balanced_parts, ignore_index=True)
        
        self.metadata['samples_added'] = samples_added
        self.metadata['total_after'] = len(balanced_data)
        
        return balanced_data
    
    def _generate_synthetic_samples(self, minority_samples: np.ndarray, 
                                  samples_needed: int, k: int, current_count: int) -> np.ndarray:
        """Generate synthetic samples with optimized distance calculation"""
        actual_k = min(k, current_count - 1)
        synthetic_samples = []
        
        # Ensure data is numeric
        minority_samples = minority_samples.astype(np.float32)
        
        print(f"    Computing distances for {current_count} samples...")
        
        # Use batch processing for large datasets
        batch_size = min(1000, current_count)
        
        for i in range(0, samples_needed, batch_size):
            batch_end = min(i + batch_size, samples_needed)
            batch_size_actual = batch_end - i
            
            batch_samples = []
            
            for j in range(batch_size_actual):
                # Randomly choose a sample
                idx = np.random.randint(0, current_count)
                x_i = minority_samples[idx]
                
                # Find k nearest neighbors using efficient distance calculation
                distances = np.sqrt(np.sum((minority_samples - x_i) ** 2, axis=1))
                nearest_indices = np.argsort(distances)[1:actual_k+1]  # Exclude itself
                
                if len(nearest_indices) > 0:
                    # Randomly choose a neighbor
                    neighbor_idx = nearest_indices[np.random.randint(0, len(nearest_indices))]
                    x_zi = minority_samples[neighbor_idx]
                    
                    # Generate synthetic sample
                    lambda_val = np.random.uniform(0, 1)
                    x_new = x_i + lambda_val * (x_zi - x_i)
                    
                    batch_samples.append(x_new)
            
            if batch_samples:
                synthetic_samples.extend(batch_samples)
            
            if (i // batch_size) % 10 == 0:  # Progress update every 10 batches
                print(f"    Progress: {min(i + batch_size, samples_needed):,}/{samples_needed:,} samples")
        
        return np.array(synthetic_samples) if synthetic_samples else np.array([])
    
    def validate_and_compare(self, original_data: pd.DataFrame, 
                           balanced_data: pd.DataFrame) -> Dict[str, float]:
        """Validate balancing results and compare distributions"""
        print("\n" + "="*70)
        print("BALANCING RESULTS VALIDATION")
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
            
            print(f"{class_name:<25} {before:>10,} {after:>10,} {change:>+10,} {change_percent:>11.1f}%")
        
        total_added = len(balanced_data) - len(original_data)
        print(f"\nSummary:")
        print(f"  Total samples added: {total_added:,}")
        print(f"  Final training set size: {len(balanced_data):,}")
        print(f"  Memory usage reduction: Efficient chunk-based processing")
        
        self.metadata['percentage_changes'] = percentage_changes
        self.metadata['total_samples_added'] = total_added
        
        return percentage_changes

    def save_balanced_data(self, balanced_data: pd.DataFrame) -> None:
        """Save balanced dataset with robust error handling and multiple fallbacks"""
        print("\n" + "="*70)
        print("ROBUST DATA SAVING WITH FALLBACKS")
        print("="*70)
        
        # Save metadata first (small file, always works)
        metadata_path = self.data_dir / 'smote_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"✓ SMOTE metadata saved: {metadata_path}")
        
        # Try multiple save methods
        save_success = False
        save_methods = [
            ('CSV chunks', self._save_csv_chunks),
            ('Pickle', self._save_pickle),
            ('CSV direct', self._save_csv_direct)
        ]
        
        for method_name, save_func in save_methods:
            if save_success:
                break
                
            print(f"\nTrying {method_name}...")
            try:
                save_func(balanced_data)
                print(f"✓ Successfully saved using {method_name}")
                save_success = True
            except Exception as e:
                print(f"❌ {method_name} failed: {e}")
        
        if not save_success:
            print("\n🚨 ALL SAVE METHODS FAILED!")
            print("Trying emergency save to current directory...")
            try:
                # Emergency save to current directory
                balanced_data.to_csv('EMERGENCY_train_balanced.csv', index=False)
                print("✓ Emergency CSV save successful!")
                save_success = True
            except Exception as e:
                print(f"❌ Emergency save failed: {e}")
                raise Exception("All save methods failed - check disk space and permissions")
        
        # Save distribution summary
        self._save_distribution_table()
        print("\n🎉 ALL DATA SUCCESSFULLY SAVED!")

    def _save_csv_chunks(self, data: pd.DataFrame) -> None:
        """Save data in small CSV chunks"""
        output_path = self.data_dir / 'train_balanced.csv'
        chunk_size = 50000
        
        # Remove existing file if it exists
        if output_path.exists():
            output_path.unlink()
        
        for i in range(0, len(data), chunk_size):
            chunk = data[i:i + chunk_size]
            mode = 'w' if i == 0 else 'a'
            header = i == 0
            
            chunk.to_csv(output_path, mode=mode, header=header, index=False)
            
            if (i // chunk_size) % 50 == 0:  # Progress every 50 chunks
                print(f"  Progress: {min(i + chunk_size, len(data)):,}/{len(data):,}")

    def _save_pickle(self, data: pd.DataFrame) -> None:
        """Save data as pickle file"""
        output_path = self.data_dir / 'train_balanced.pkl'
        data.to_pickle(output_path)

    def _save_csv_direct(self, data: pd.DataFrame) -> None:
        """Save data as single CSV (last resort)"""
        output_path = self.data_dir / 'train_balanced_single.csv'
        data.to_csv(output_path, index=False)
    
    def _save_distribution_table(self):
        """Save distribution table in the format of Table 3.4"""
        print("\n" + "="*70)
        print("DISTRIBUTION SUMMARY (Table 3.4 Format)")
        print("="*70)
        
        original_counts = self.metadata.get('original_distribution', {})
        percentage_changes = self.metadata.get('percentage_changes', {})
        
        # Calculate approximate after counts
        after_counts = {}
        for class_name, change_pct in percentage_changes.items():
            before = self.metadata['total_before'] * (original_counts.get(class_name, 0) / 100)
            after = before * (1 + change_pct / 100)
            after_counts[class_name] = int(after)
        
        print(f"{'Class':<20} {'Before':>12} {'After':>12} {'Change':>12} {'Change %':>12}")
        print("-" * 70)
        
        for class_name in sorted(percentage_changes.keys()):
            before = int(self.metadata['total_before'] * (original_counts.get(class_name, 0) / 100))
            after = after_counts.get(class_name, before)
            change = after - before
            change_pct = percentage_changes.get(class_name, 0)
            
            print(f"{class_name:<20} {before:>12,} {after:>12,} {change:>+12,} {change_pct:>11.1f}%")
    
    def run_complete_pipeline(self) -> pd.DataFrame:
        """
        Run complete imbalance handling pipeline
        Returns: Balanced training data
        """
        print("IMPLEMENTING CLASS IMBALANCE HANDLING WITH SMOTE")
        print("Section 3.2.2.5: Addressing Class Imbalance")
        print("Algorithm 3: Class Imbalance Handling with SMOTE")
        print("="*70)
        
        try:
            # Step 1: Load and preprocess data
            print("1. Loading training data...")
            train_data = self.load_data_in_chunks(self.data_dir / 'train_dataset.csv')
            
            print("2. Preprocessing features...")
            train_data = self.preprocess_features(train_data)
            
            # Step 2: Analyze distribution
            print("3. Analyzing class distribution...")
            distribution_info = self.analyze_distribution(train_data)
            
            # Step 3: Apply SMOTE
            print("4. Applying memory-efficient SMOTE...")
            balanced_data = self.efficient_smote_application(train_data, k=5)
            
            # Step 4: Validate results
            print("5. Validating balancing results...")
            self.validate_and_compare(train_data, balanced_data)
            
            # Step 5: Save results
            print("6. Saving balanced data...")
            self.save_balanced_data(balanced_data)
            
            print("\n" + "="*70)
            print("🎯 CLASS IMBALANCE HANDLING COMPLETED SUCCESSFULLY!")
            print("="*70)
            
            # Clean up memory
            del train_data
            gc.collect()
            
            return balanced_data
            
        except Exception as e:
            print(f"❌ Error in imbalance handling pipeline: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Main execution function"""
    try:
        # Initialize handler with memory optimization
        handler = MemoryEfficientImbalanceHandler(data_dir="./", chunk_size=100000)
        
        # Run complete pipeline
        balanced_data = handler.run_complete_pipeline()
        
        print("✓ Pipeline completed. Balanced data ready for sequence preparation.")
        return balanced_data
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    balanced_data = main()