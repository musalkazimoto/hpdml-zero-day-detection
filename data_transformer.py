"""
CIC-IDS-2017 Data Transformer for Zero-Day Attack Detection
Fixed Version - Properly Handles Web Attack Labels
Implements Section 3.2.2.3: Data Transformation and Encoding
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils import shuffle
import pickle
import json
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class CICIDS2017DataTransformer:
    """
    Fixed data transformation pipeline that properly handles Web Attack labels
    """
    
    def __init__(self, data_path: str = "feature_engineered_data.csv"):
        self.data_path = Path(data_path)
        self.engineered_data = None
        self.transformed_data = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = []
        self.chunk_size = 100000
        
        # Define zero-day attack categories (to be isolated later)
        self.zero_day_categories = [
            'Web_Attack_Brute_Force',
            'Web_Attack_XSS', 
            'Web_Attack_SQL_Injection',
            'Infiltration'
        ]
        
    def step1_load_data_integrity_check(self) -> pd.DataFrame:
        """
        Step 1: Data Loading and Integrity Check
        """
        print("="*70)
        print("STEP 1: DATA LOADING AND INTEGRITY CHECK")
        print("="*70)
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Feature engineered data not found at {self.data_path}")
        
        print("Loading feature-engineered dataset...")
        self.engineered_data = pd.read_csv(self.data_path, low_memory=False)
        
        # Clean column names
        self.engineered_data.columns = self.engineered_data.columns.str.strip()
        
        print(f"✓ Loaded dataset: {len(self.engineered_data):,} rows, {self.engineered_data.shape[1]} columns")
        
        # Diagnose missing values
        self._diagnose_missing_values(self.engineered_data)
        
        return self.engineered_data
    
    def _diagnose_missing_values(self, df: pd.DataFrame):
        """Diagnose and report missing values"""
        missing_values = df.isnull().sum()
        total_missing = missing_values.sum()
        
        if total_missing > 0:
            print(f"❌ Found {total_missing} missing values:")
            for col, missing_count in missing_values[missing_values > 0].items():
                print(f"  - {col}: {missing_count} missing values")
            df.fillna(0, inplace=True)
            print("✓ Missing values filled with 0")
        else:
            print("✓ No missing values found")
    
    def step2_label_analysis_encoding(self) -> Tuple[pd.DataFrame, LabelEncoder]:
        """
        Step 2: Label Analysis and Encoding with Zero-Day Preparation
        """
        print("\n" + "="*70)
        print("STEP 2: LABEL ANALYSIS AND ENCODING")
        print("="*70)
        
        if self.engineered_data is None:
            self.step1_load_data_integrity_check()
        
        # Analyze labels before consolidation
        print("Original Label Distribution:")
        original_distribution = self.engineered_data['Label'].value_counts()
        for label, count in original_distribution.items():
            percentage = (count / len(self.engineered_data)) * 100
            print(f"  {label:<30}: {count:>8,} samples ({percentage:6.2f}%)")
        
        # Strategic label consolidation - KEEP WEB ATTACKS SEPARATE
        consolidated_data = self._consolidate_attack_categories(self.engineered_data)
        
        # Apply label encoding
        self.label_encoder = LabelEncoder()
        consolidated_data['label_encoded'] = self.label_encoder.fit_transform(consolidated_data['Label'])
        
        # Add zero-day identification flag
        consolidated_data['is_zero_day'] = consolidated_data['Label'].isin(self.zero_day_categories)
        
        print("✓ Label encoding completed")
        print(f"  Original classes: {len(self.engineered_data['Label'].unique())}")
        print(f"  Consolidated classes: {len(consolidated_data['Label'].unique())}")
        print(f"  Encoded classes: {len(self.label_encoder.classes_)}")
        
        # Display zero-day attack information
        zero_day_stats = consolidated_data['is_zero_day'].value_counts()
        zero_day_samples = zero_day_stats.get(True, 0)
        known_attack_samples = zero_day_stats.get(False, 0)
        
        print(f"\nZero-Day Attack Preparation:")
        print(f"  Known attacks (training/validation): {known_attack_samples:,} samples")
        print(f"  Zero-day attacks (test only): {zero_day_samples:,} samples")
        print(f"  Zero-day categories: {len(self.zero_day_categories)}")
        
        # Display encoding mapping with zero-day identification
        print("\nLabel Encoding Mapping:")
        print("  [Z] = Zero-Day Attack (isolated for testing)")
        print("  [K] = Known Attack (used for training/validation)")
        print("-" * 50)
        for i, class_name in enumerate(self.label_encoder.classes_):
            attack_type = "[Z]" if class_name in self.zero_day_categories else "[K]"
            count = len(consolidated_data[consolidated_data['Label'] == class_name])
            print(f"  {attack_type} {class_name:<25} → {i:2d} ({count:>7,} samples)")
        
        self.engineered_data = consolidated_data
        return consolidated_data, self.label_encoder
    
    def _consolidate_attack_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fixed consolidation - properly handles Web Attack labels with different formats
        """
        print("\nConsolidating attack categories (keeping Web Attacks separate)...")
        
        # Create a copy to avoid modifying original data
        consolidated_df = df.copy()
        
        # First, let's see what Web Attack labels we actually have
        web_attack_labels = [label for label in consolidated_df['Label'].unique() if 'Web Attack' in label]
        print(f"  Found Web Attack labels: {web_attack_labels}")
        
        # Define consolidation mapping with flexible Web Attack handling
        consolidation_map = {}
        
        # DoS Attacks consolidation
        consolidation_map.update({
            'DoS Hulk': 'DoS',
            'DoS GoldenEye': 'DoS', 
            'DoS slowloris': 'DoS',
            'DoS Slowhttptest': 'DoS',
        })
        
        # Brute Force consolidation
        consolidation_map.update({
            'FTP-Patator': 'Brute_Force',
            'SSH-Patator': 'Brute_Force',
        })
        
        # Web Attacks - handle all possible formats
        for web_label in web_attack_labels:
            if 'Brute Force' in web_label:
                consolidation_map[web_label] = 'Web_Attack_Brute_Force'
            elif 'XSS' in web_label:
                consolidation_map[web_label] = 'Web_Attack_XSS'
            elif 'Sql Injection' in web_label:
                consolidation_map[web_label] = 'Web_Attack_SQL_Injection'
        
        # Keep other categories as is
        consolidation_map.update({
            'BENIGN': 'BENIGN',
            'PortScan': 'PortScan',
            'DDoS': 'DDoS',
            'Bot': 'Bot',
            'Infiltration': 'Infiltration',
            'Heartbleed': 'Heartbleed'
        })
        
        print(f"  Consolidation mapping: {len(consolidation_map)} entries")
        
        # Apply consolidation
        original_labels = consolidated_df['Label'].unique()
        consolidated_df['Label'] = consolidated_df['Label'].map(consolidation_map)
        
        # Handle any unmapped labels by keeping original values
        unmapped_mask = consolidated_df['Label'].isna()
        if unmapped_mask.any():
            unmapped_unique = consolidated_df.loc[unmapped_mask, 'Label'].unique()
            print(f"  Found {unmapped_mask.sum()} unmapped labels: {unmapped_unique}")
            print("  Using original values for unmapped labels")
            consolidated_df.loc[unmapped_mask, 'Label'] = df.loc[unmapped_mask, 'Label']
        
        # Verify no NaN values remain
        if consolidated_df['Label'].isna().any():
            print("  Warning: Some labels still contain NaN values after consolidation")
            consolidated_df['Label'] = consolidated_df['Label'].fillna('Unknown')
        
        print("✓ Attack category consolidation completed")
        print(f"  Original categories: {len(original_labels)}")
        print(f"  Consolidated categories: {len(consolidated_df['Label'].unique())}")
        
        # Display final category distribution
        final_distribution = consolidated_df['Label'].value_counts()
        print("\nFinal Category Distribution:")
        for label, count in final_distribution.items():
            percentage = (count / len(consolidated_df)) * 100
            attack_type = "[Z]" if label in self.zero_day_categories else "[K]"
            print(f"  {attack_type} {label:<25}: {count:>8,} samples ({percentage:6.2f}%)")
        
        return consolidated_df
    
    def step3_robust_numerical_scaling(self) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Step 3: Robust Numerical Feature Scaling
        """
        print("\n" + "="*70)
        print("STEP 3: ROBUST NUMERICAL FEATURE SCALING")
        print("="*70)
        
        if self.engineered_data is None:
            self.step2_label_analysis_encoding()
        
        # Identify numerical features (exclude labels and source_file)
        numerical_features = self._identify_numerical_features(self.engineered_data)
        self.feature_names = numerical_features
        
        print(f"Identified {len(numerical_features)} numerical features for scaling")
        
        # Create copy for transformation
        transformed_data = self.engineered_data.copy()
        
        # Step 3.1: Outlier capping at 1st and 99th percentiles
        print("Applying outlier capping (1st-99th percentiles)...")
        outlier_summary = []
        for feature in numerical_features:
            outliers_capped = self._apply_outlier_capping(transformed_data, feature)
            outlier_summary.append((feature, outliers_capped))
        
        # Display outlier summary
        print("\nOutlier Capping Summary (Top 15 features):")
        outlier_summary.sort(key=lambda x: x[1], reverse=True)
        for feature, count in outlier_summary[:15]:
            print(f"  {feature:<30}: {count:>6,} outliers capped")
        
        # Step 3.2: Standardization
        print("\nApplying standardization (Zero mean, unit variance)...")
        self.scaler = StandardScaler()
        
        # Fit and transform numerical features
        scaled_features = self.scaler.fit_transform(transformed_data[numerical_features])
        
        # Create DataFrame with scaled features
        scaled_df = pd.DataFrame(scaled_features, columns=numerical_features, index=transformed_data.index)
        
        # Combine with non-numerical columns
        non_numerical_cols = ['Label', 'label_encoded', 'is_zero_day', 'source_file']
        available_non_numerical = [col for col in non_numerical_cols if col in transformed_data.columns]
        
        final_transformed = pd.concat([
            scaled_df,
            transformed_data[available_non_numerical]
        ], axis=1)
        
        # Verify normalization
        self._verify_normalization(final_transformed, numerical_features)
        
        self.transformed_data = final_transformed
        return final_transformed, self.scaler
    
    def _identify_numerical_features(self, df: pd.DataFrame) -> List[str]:
        """Identify numerical features excluding labels and metadata"""
        numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove non-feature columns
        non_feature_cols = ['label_encoded', 'is_zero_day', 'source_file']
        numerical_features = [col for col in numerical_features if col not in non_feature_cols]
        
        return numerical_features
    
    def _apply_outlier_capping(self, df: pd.DataFrame, feature: str) -> int:
        """Apply outlier capping at 1st and 99th percentiles, return count of outliers capped"""
        lower_bound = df[feature].quantile(0.01)
        upper_bound = df[feature].quantile(0.99)
        
        # Count outliers before capping
        outliers_before = ((df[feature] < lower_bound) | (df[feature] > upper_bound)).sum()
        
        if outliers_before > 0:
            df[feature] = np.clip(df[feature], lower_bound, upper_bound)
        
        return outliers_before
    
    def _verify_normalization(self, df: pd.DataFrame, numerical_features: List[str]):
        """Verify normalization achieved zero mean and unit variance"""
        print("Verifying normalization...")
        
        verification_results = []
        for feature in numerical_features[:10]:  # Check first 10 features
            mean_val = df[feature].mean()
            std_val = df[feature].std()
            verification_results.append((feature, mean_val, std_val))
        
        print("Normalization Verification (First 10 features):")
        print(f"{'Feature':<30} {'Mean':>10} {'Std':>10}")
        print("-" * 55)
        for feature, mean, std in verification_results:
            status = "✓" if abs(mean) < 0.1 and abs(std - 1) < 0.1 else "⚠"
            print(f"{status} {feature:<28} {mean:>9.3f} {std:>9.3f}")
        
        # Overall assessment
        all_means = [abs(df[feature].mean()) for feature in numerical_features]
        all_stds = [abs(df[feature].std() - 1) for feature in numerical_features]
        
        mean_achievement = sum(1 for m in all_means if m < 0.1) / len(all_means) * 100
        std_achievement = sum(1 for s in all_stds if s < 0.1) / len(all_stds) * 100
        
        print(f"\nNormalization Achievement:")
        print(f"  Features with near-zero mean (<0.1): {mean_achievement:.1f}%")
        print(f"  Features with unit variance (0.9-1.1): {std_achievement:.1f}%")
        
        if mean_achievement > 95 and std_achievement > 95:
            print("✓ Excellent normalization achieved!")
        else:
            print("⚠ Normalization may need adjustment")
    
    def step4_data_persistence(self):
        """
        Step 4: Data Persistence
        """
        print("\n" + "="*70)
        print("STEP 4: DATA PERSISTENCE")
        print("="*70)
        
        if self.transformed_data is None:
            self.step3_robust_numerical_scaling()
        
        # Save transformed data in chunks
        self._save_chunks(self.transformed_data, "transformed_data_chunk_")
        
        # Save transformation metadata
        self._save_transformation_metadata()
        
        # Save final transformed dataset
        final_output_path = "transformed_cicids2017_fixed.csv"
        self.transformed_data.to_csv(final_output_path, index=False)
        print(f"✓ Final transformed dataset saved to: {final_output_path}")
        print(f"✓ File size: {Path(final_output_path).stat().st_size / (1024**3):.2f} GB")
        
        # Display zero-day attack summary
        zero_day_summary = self.transformed_data['is_zero_day'].value_counts()
        print(f"\nZero-Day Attack Summary:")
        print(f"  Known attacks: {zero_day_summary.get(False, 0):,} samples")
        print(f"  Zero-day attacks: {zero_day_summary.get(True, 0):,} samples")
        
        # Show individual zero-day attack counts
        print("\nIndividual Zero-Day Attack Counts:")
        for attack_type in self.zero_day_categories:
            count = len(self.transformed_data[self.transformed_data['Label'] == attack_type])
            print(f"  {attack_type:<25}: {count:>6,} samples")
    
    def _save_chunks(self, df: pd.DataFrame, chunk_prefix: str):
        """Save data in chunks for memory efficiency"""
        print("Saving data in chunks...")
        
        total_chunks = (len(df) // self.chunk_size) + 1
        
        for chunk_idx in range(total_chunks):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min((chunk_idx + 1) * self.chunk_size, len(df))
            
            if start_idx >= len(df):
                break
                
            chunk = df.iloc[start_idx:end_idx]
            chunk_path = f"{chunk_prefix}{chunk_idx:03d}.csv"
            chunk.to_csv(chunk_path, index=False)
        
        print(f"✓ Data saved in {total_chunks} chunks with prefix: {chunk_prefix}")
    
    def _save_transformation_metadata(self):
        """Save transformation artifacts for reproducibility"""
        print("Saving transformation metadata...")
        
        # Save scaler
        with open('standard_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save label encoder
        with open('label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save feature names
        with open('feature_names.json', 'w') as f:
            json.dump(self.feature_names, f)
        
        # Save transformation summary with zero-day information
        summary = {
            'original_features': len(self.feature_names),
            'total_samples': len(self.transformed_data),
            'label_classes': list(self.label_encoder.classes_),
            'label_class_mapping': {str(cls): int(idx) for idx, cls in enumerate(self.label_encoder.classes_)},
            'zero_day_categories': self.zero_day_categories,
            'known_attack_categories': [cls for cls in self.label_encoder.classes_ if cls not in self.zero_day_categories],
            'feature_names': self.feature_names,
            'transformation_date': pd.Timestamp.now().isoformat(),
            'consolidation_strategy': 'Web_Attacks_Separate_For_ZeroDay_Evaluation',
            'outlier_capping_applied': True,
            'standardization_applied': True
        }
        
        with open('transformation_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("✓ Transformation metadata saved:")
        print("  - standard_scaler.pkl (StandardScaler object)")
        print("  - label_encoder.pkl (LabelEncoder object)") 
        print("  - feature_names.json (Feature names list)")
        print("  - transformation_summary.json (Process summary with zero-day info)")
    
    def implement_algorithm2(self) -> Tuple[pd.DataFrame, StandardScaler, LabelEncoder]:
        """
        Implements complete Algorithm 2: Data Transformation and Encoding Pipeline
        """
        print("IMPLEMENTING ALGORITHM 2: DATA TRANSFORMATION AND ENCODING")
        print("="*70)
        
        # Step 1: Data Loading and Integrity Check
        engineered_data = self.step1_load_data_integrity_check()
        
        # Step 2: Label Analysis and Encoding
        encoded_data, label_encoder = self.step2_label_analysis_encoding()
        
        # Step 3: Robust Numerical Feature Scaling
        transformed_data, scaler = self.step3_robust_numerical_scaling()
        
        # Step 4: Data Persistence
        self.step4_data_persistence()
        
        print(f"\n" + "="*70)
        print("ALGORITHM 2 COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"✓ Final transformed dataset: {transformed_data.shape}")
        print(f"✓ Numerical features scaled: {len(self.feature_names)}")
        print(f"✓ Label classes encoded: {len(label_encoder.classes_)}")
        print(f"✓ Zero-day attacks identified: {len(self.zero_day_categories)} categories")
        print(f"✓ Individual Web Attack tracking enabled")
        print(f"✓ Transformation artifacts saved for reproducibility")
        
        return transformed_data, scaler, label_encoder

def main():
    """Main execution function"""
    print("CIC-IDS-2017 Data Transformer for Zero-Day Attack Detection")
    print("Fixed Version - Proper Web Attack Label Handling\n")
    
    # Initialize transformer
    transformer = CICIDS2017DataTransformer()
    
    try:
        # Implement complete Algorithm 2
        transformed_data, scaler, label_encoder = transformer.implement_algorithm2()
        
        print(f"\n✓ Data transformation pipeline completed successfully!")
        print(f"✓ Dataset ready for zero-day simulation and HPDML model training")
        print(f"✓ Individual Web Attack accuracy tracking enabled")
        print(f"✓ All transformation artifacts saved for reproducibility")
        
        return transformer, transformed_data, scaler, label_encoder
        
    except Exception as e:
        print(f"❌ Error in data transformation: {e}")
        raise

if __name__ == "__main__":
    transformer, transformed_data, scaler, label_encoder = main()