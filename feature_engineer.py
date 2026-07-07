"""
CIC-IDS-2017 Feature Engineering for Zero-Day Attack Detection
Memory-Efficient Version - Processes data in chunks to save memory
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mutual_info_score
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class CICIDS2017FeatureEngineer:
    """
    Memory-efficient feature engineering and selection pipeline
    Processes data in chunks to handle large dataset
    """
    
    def __init__(self, data_path: str = "cleaned_cicids2017.csv"):
        self.data_path = Path(data_path)
        self.cleaned_data = None
        self.engineered_data = None
        self.feature_scores = {}
        self.optimal_features = []
        self.chunk_size = 100000  # Process 100K rows at a time
        
    def load_cleaned_data(self) -> pd.DataFrame:
        """Load the cleaned dataset from previous step"""
        print("=== Loading Cleaned Dataset for Feature Engineering ===")
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Cleaned dataset not found at {self.data_path}")
        
        self.cleaned_data = pd.read_csv(self.data_path, low_memory=False)
        print(f"✓ Loaded cleaned dataset: {len(self.cleaned_data):,} rows, {self.cleaned_data.shape[1]} columns")
        
        # Clean column names (remove leading/trailing spaces)
        self.cleaned_data.columns = self.cleaned_data.columns.str.strip()
        
        return self.cleaned_data
    
    def step1_feature_engineering_chunked(self) -> pd.DataFrame:
        """
        Step 1: Feature Engineering - Memory Efficient Chunked Version
        """
        print("\n" + "="*70)
        print("STEP 1: FEATURE ENGINEERING (Memory Efficient)")
        print("="*70)
        
        if self.cleaned_data is None:
            self.load_cleaned_data()
        
        print("Creating domain-informed features in chunks...")
        
        # Process data in chunks
        chunks = []
        total_chunks = (len(self.cleaned_data) // self.chunk_size) + 1
        
        for chunk_idx in range(total_chunks):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min((chunk_idx + 1) * self.chunk_size, len(self.cleaned_data))
            
            if start_idx >= len(self.cleaned_data):
                break
                
            chunk = self.cleaned_data.iloc[start_idx:end_idx].copy()
            print(f"  Processing chunk {chunk_idx + 1}/{total_chunks} ({len(chunk):,} rows)")
            
            # Feature Engineering
            chunk['flow_packet_ratio'] = (
                chunk['Total Fwd Packets'] / 
                chunk['Flow Duration'].replace(0, 1)
            )
            
            chunk['average_packet_size'] = (
                chunk['Total Length of Fwd Packets'] / 
                chunk['Total Fwd Packets'].replace(0, 1)
            )
            
            chunk['packet_size_variation'] = (
                chunk['Fwd Packet Length Std'] / 
                chunk['Fwd Packet Length Mean'].replace(0, 1)
            )
            
            chunk['flow_intensity'] = (
                chunk['Total Fwd Packets'] / 
                chunk['Flow IAT Mean'].replace(0, 1)
            )
            
            chunk['bidirectional_ratio'] = (
                chunk['Total Fwd Packets'] / 
                chunk['Total Backward Packets'].replace(0, 1)
            )
            
            # Handle infinite values
            chunk = chunk.replace([np.inf, -np.inf], np.nan)
            
            # Fill NaN values
            for new_feature in ['flow_packet_ratio', 'average_packet_size', 'packet_size_variation', 
                              'flow_intensity', 'bidirectional_ratio']:
                chunk[new_feature] = chunk[new_feature].fillna(0)
            
            chunks.append(chunk)
        
        # Combine all chunks
        engineered_dataset = pd.concat(chunks, ignore_index=True)
        
        print(f"✓ Feature engineering completed")
        print(f"  Original features: {self.cleaned_data.shape[1]}")
        print(f"  New features: {engineered_dataset.shape[1] - self.cleaned_data.shape[1]}")
        print(f"  Total features: {engineered_dataset.shape[1]}")
        
        self.engineered_data = engineered_dataset
        return engineered_dataset
    
    def calculate_igr_chunked(self, top_k: int = 50) -> List[str]:
        """
        Memory-efficient IGR calculation using sampling
        """
        print("\n" + "="*70)
        print("STEP 2.1: INFORMATION GAIN RATIO (Memory Efficient)")
        print("="*70)
        
        if self.engineered_data is None:
            self.step1_feature_engineering_chunked()
        
        # Use stratified sampling to reduce memory usage
        print("Using stratified sampling for IGR calculation...")
        
        # Sample 20% of data for IGR calculation (balanced)
        sample_size = min(500000, len(self.engineered_data))  # Max 500K samples
        sampled_data = self.engineered_data.groupby('Label', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), sample_size // len(self.engineered_data['Label'].unique())), 
                             random_state=42)
        )
        
        print(f"Using {len(sampled_data):,} samples for IGR calculation")
        
        # Prepare features and target
        X = sampled_data.select_dtypes(include=[np.number])
        y = sampled_data['Label']
        
        # Remove non-feature columns
        non_feature_cols = ['source_file']
        X = X.drop(columns=[col for col in non_feature_cols if col in X.columns], errors='ignore')
        
        print(f"Calculating IGR scores for {X.shape[1]} features...")
        
        # Calculate IGR scores for each feature
        feature_scores = []
        for feature_name in X.columns:
            if feature_name == 'Label':
                continue
                
            # Discretize continuous features
            feature_data = pd.cut(X[feature_name], bins=10, labels=False)
            igr_score = mutual_info_score(feature_data, y)
            feature_scores.append((feature_name, igr_score))
        
        # Sort features by IGR score descending
        feature_scores.sort(key=lambda x: x[1], reverse=True)
        self.feature_scores = dict(feature_scores)
        
        # Select top-k features
        F_candidate = [feature for feature, score in feature_scores[:top_k]]
        
        print(f"✓ IGR filtering completed")
        print(f"  Top {top_k} features selected from {len(feature_scores)} total features")
        print(f"  IGR score range: {feature_scores[0][1]:.4f} (max) to {feature_scores[top_k-1][1]:.4f} (min)")
        
        # Display top 10 features
        print(f"\nTop 10 features by IGR:")
        for i, (feature, score) in enumerate(feature_scores[:10]):
            print(f"  {i+1:2d}. {feature:<30} IGR: {score:.4f}")
        
        return F_candidate
    
    def rfecv_memory_efficient(self, F_candidate: List[str], cv_folds: int = 3, sample_size: int = 300000) -> List[str]:
        """
        Memory-efficient RFECV using stratified sampling
        """
        print("\n" + "="*70)
        print("STEP 2.2: MEMORY-EFFICIENT RFECV")
        print("="*70)
        
        if self.engineered_data is None:
            self.step1_feature_engineering_chunked()
        
        # Use stratified sampling for RFECV
        print("Using stratified sampling for RFECV...")
        
        # Sample data for RFECV (balanced)
        sampled_data = self.engineered_data.groupby('Label', group_keys=False).apply(
            lambda x: x.sample(n=min(len(x), sample_size // len(self.engineered_data['Label'].unique())), 
                             random_state=42)
        )
        
        print(f"Using {len(sampled_data):,} samples for RFECV")
        
        # Prepare data with candidate features
        X = sampled_data[F_candidate]
        y = sampled_data['Label']
        
        print(f"Starting RFECV with {len(F_candidate)} candidate features...")
        print(f"Using {cv_folds}-fold stratified cross-validation")
        
        # Use simpler RandomForest to save memory
        base_estimator = RandomForestClassifier(
            n_estimators=50,  # Reduced for memory
            max_depth=10,     # Limit depth
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        # Initialize RFECV with reduced parameters
        rfecv = RFECV(
            estimator=base_estimator,
            step=2,  # Remove 2 features at a time to speed up
            cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit RFECV
        print("Fitting RFECV with memory-efficient settings...")
        rfecv.fit(X, y)
        
        # Get optimal features
        F_optimal = [F_candidate[i] for i in range(len(F_candidate)) if rfecv.support_[i]]
        
        print(f"✓ RFECV selection completed")
        print(f"  Optimal number of features: {rfecv.n_features_}")
        print(f"  Best cross-validation score: {rfecv.cv_results_['mean_test_score'].max():.4f}")
        print(f"  Features reduced: {len(F_candidate)} → {len(F_optimal)}")
        
        # Display feature importance ranking
        feature_importance = pd.DataFrame({
            'feature': F_candidate,
            'selected': rfecv.support_,
            'ranking': rfecv.ranking_
        }).sort_values('ranking')
        
        print(f"\nTop 15 optimal features by RFECV ranking:")
        for i, row in feature_importance.head(15).iterrows():
            status = "✓" if row['selected'] else "✗"
            print(f"  {status} Rank {row['ranking']:2d}: {row['feature']}")
        
        self.optimal_features = F_optimal
        return F_optimal
    
    def implement_algorithm1_memory_efficient(self, top_k_igr: int = 50, cv_folds: int = 3) -> Tuple[pd.DataFrame, List[str]]:
        """
        Memory-efficient implementation of Algorithm 1
        """
        print("IMPLEMENTING ALGORITHM 1: MEMORY-EFFICIENT VERSION")
        print("="*70)
        
        # Step 1: Feature Engineering (Chunked)
        engineered_data = self.step1_feature_engineering_chunked()
        
        # Step 2.1: IGR Filtering (Sampled)
        F_candidate = self.calculate_igr_chunked(top_k=top_k_igr)
        
        # Step 2.2: RFECV Selection (Memory Efficient)
        F_optimal = self.rfecv_memory_efficient(F_candidate, cv_folds=cv_folds)
        
        # Create final dataset with optimal features
        optimal_features_with_target = F_optimal + ['Label', 'source_file']
        final_dataset = engineered_data[optimal_features_with_target]
        
        print(f"\n" + "="*70)
        print("ALGORITHM 1 COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"✓ Final dataset shape: {final_dataset.shape}")
        print(f"✓ Optimal features selected: {len(F_optimal)}")
        print(f"✓ Memory efficiency: {final_dataset.shape[1]} features vs original {engineered_data.shape[1]}")
        print(f"✓ Feature reduction: {((engineered_data.shape[1] - final_dataset.shape[1]) / engineered_data.shape[1]) * 100:.1f}%")
        
        return final_dataset, F_optimal
    
    def save_engineered_dataset(self, dataset: pd.DataFrame, output_path: str = "feature_engineered_data.csv"):
        """Save the feature-engineered dataset"""
        # Save in chunks to avoid memory issues
        print(f"Saving dataset in chunks...")
        dataset.to_csv(output_path, index=False)
        print(f"✓ Feature-engineered dataset saved to: {output_path}")
        print(f"✓ File size: {Path(output_path).stat().st_size / (1024**3):.2f} GB")
    
    def save_feature_metadata(self, output_path: str = "feature_selection_metadata.csv"):
        """Save feature selection metadata for documentation"""
        metadata = []
        for feature, igr_score in self.feature_scores.items():
            metadata.append({
                'feature': feature,
                'igr_score': igr_score,
                'selected_in_optimal': feature in self.optimal_features
            })
        
        metadata_df = pd.DataFrame(metadata).sort_values('igr_score', ascending=False)
        metadata_df.to_csv(output_path, index=False)
        print(f"✓ Feature selection metadata saved to: {output_path}")

def main():
    """Main execution function"""
    print("CIC-IDS-2017 Feature Engineering for Zero-Day Attack Detection")
    print("Memory-Efficient Version - Processes Data in Chunks\n")
    
    # Initialize feature engineer
    engineer = CICIDS2017FeatureEngineer()
    
    try:
        # Implement memory-efficient Algorithm 1
        final_dataset, optimal_features = engineer.implement_algorithm1_memory_efficient(
            top_k_igr=50,    # Select top 50 features in IGR stage
            cv_folds=3       # Use 3-fold cross-validation to save memory
        )
        
        # Save results
        engineer.save_engineered_dataset(final_dataset)
        engineer.save_feature_metadata()
        
        print(f"\n✓ Feature engineering pipeline completed successfully!")
        print(f"✓ Optimal features identified: {len(optimal_features)}")
        print(f"✓ Dataset ready for data transformation and HPDML modeling")
        
        return engineer, final_dataset, optimal_features
        
    except Exception as e:
        print(f"❌ Error in feature engineering: {e}")
        raise

if __name__ == "__main__":
    engineer, final_dataset, optimal_features = main()