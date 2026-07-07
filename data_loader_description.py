"""
CIC-IDS-2017 Data Loader for Zero-Day Attack Detection
Fixed version - handles column name formatting issues
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, List

class CICIDS2017Loader:
    """
    Loader for CIC-IDS-2017 dataset with comprehensive analysis
    matching the dissertation description.
    """
    
    def __init__(self, dataset_path: str = "/mnt/e/HPDML/CIC-IDS-2017"):
        self.dataset_path = Path(dataset_path)
        self.files = {
            'Monday': 'Monday-WorkingHours.pcap_ISCX.csv',
            'Tuesday': 'Tuesday-WorkingHours.pcap_ISCX.csv', 
            'Wednesday': 'Wednesday-workingHours.pcap_ISCX.csv',
            'Thursday_Morning': 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
            'Thursday_Afternoon': 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
            'Friday_Morning': 'Friday-WorkingHours-Morning.pcap_ISCX.csv',
            'Friday_Afternoon_DDoS': 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
            'Friday_Afternoon_PortScan': 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'
        }
        self.raw_stats = {}
        self.consolidated_data = None
        
    def validate_dataset_access(self) -> bool:
        """Verify all dataset files are accessible"""
        print("=== CIC-IDS-2017 Dataset Validation ===")
        missing_files = []
        
        for day, filename in self.files.items():
            file_path = self.dataset_path / filename
            if file_path.exists():
                print(f"✓ {day}: {filename}")
            else:
                print(f"✗ {day}: {filename} - NOT FOUND")
                missing_files.append(filename)
                
        if missing_files:
            print(f"\n❌ Missing {len(missing_files)} files. Please check dataset path.")
            return False
        print("✓ All 8 CSV files located successfully")
        return True
    
    def load_and_analyze_raw_dataset(self) -> Dict:
        """
        Load and analyze raw dataset characteristics as described in Table 3.1
        Returns statistics matching dissertation description
        """
        print("\n=== Loading Raw CIC-IDS-2017 Dataset ===")
        
        raw_stats = {}
        total_rows = 0
        total_missing = 0
        total_infinite = 0
        total_duplicates = 0
        
        for day, filename in self.files.items():
            file_path = self.dataset_path / filename
            print(f"Analyzing {filename}...")
            
            # Load data with optimized dtypes for large dataset
            df = pd.read_csv(file_path, low_memory=False)
            
            # Clean column names (remove leading/trailing spaces)
            df.columns = df.columns.str.strip()
            
            # Calculate statistics
            rows = len(df)
            missing = df.isnull().sum().sum()
            
            # Check for infinite values
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            infinite = np.isinf(df[numeric_cols]).sum().sum() if len(numeric_cols) > 0 else 0
            
            duplicates = df.duplicated().sum()
            
            raw_stats[filename] = {
                'Rows': rows,
                'Missing Values': missing,
                'Infinite Values': infinite,
                'Duplicates': duplicates
            }
            
            total_rows += rows
            total_missing += missing
            total_infinite += infinite
            total_duplicates += duplicates
            
            print(f"  Rows: {rows:,}, Missing: {missing}, Infinite: {infinite}, Duplicates: {duplicates}")
        
        # Add totals
        raw_stats['TOTAL'] = {
            'Rows': total_rows,
            'Missing Values': total_missing,
            'Infinite Values': total_infinite,
            'Duplicates': total_duplicates
        }
        
        self.raw_stats = raw_stats
        return raw_stats
    
    def consolidate_dataset(self) -> pd.DataFrame:
        """
        Consolidate all 8 files into single dataset as described
        Returns: Consolidated DataFrame with 2.8M+ samples
        """
        print("\n=== Consolidating Dataset ===")
        all_dataframes = []
        
        for day, filename in self.files.items():
            file_path = self.dataset_path / filename
            df = pd.read_csv(file_path, low_memory=False)
            
            # Clean column names
            df.columns = df.columns.str.strip()
            
            # Add source file identifier
            df['source_file'] = filename
            
            all_dataframes.append(df)
            
            print(f"Loaded {filename}: {len(df):,} rows")
        
        # Concatenate all data
        consolidated = pd.concat(all_dataframes, ignore_index=True)
        
        print(f"\n✓ Consolidated dataset: {len(consolidated):,} total rows")
        print(f"✓ Features: {consolidated.shape[1]} columns")
        
        self.consolidated_data = consolidated
        return consolidated
    
    def analyze_class_distribution(self, df: pd.DataFrame) -> Dict:
        """
        Analyze class imbalance as described in dissertation
        Returns: Class distribution statistics
        """
        print("\n=== Analyzing Class Distribution ===")
        
        # Clean column names first
        df.columns = df.columns.str.strip()
        
        # Identify label column (now it should be 'Label' after stripping)
        label_column = 'Label'
        
        if label_column not in df.columns:
            print("❌ Label column not found after cleaning. Available columns:")
            print(df.columns.tolist())
            return {}
        
        class_distribution = df[label_column].value_counts()
        
        print("Class Distribution:")
        for label, count in class_distribution.items():
            percentage = (count / len(df)) * 100
            print(f"  {label}: {count:,} samples ({percentage:.1f}%)")
        
        # Calculate imbalance ratio (Benign vs Attacks)
        benign_keywords = ['BENIGN', 'Benign', 'Normal']
        benign_labels = [label for label in class_distribution.index 
                        if any(keyword in str(label) for keyword in benign_keywords)]
        
        if benign_labels:
            benign_count = class_distribution[benign_labels[0]]
            attack_count = len(df) - benign_count
            
            benign_percentage = (benign_count / len(df)) * 100
            attack_percentage = (attack_count / len(df)) * 100
            imbalance_ratio = benign_count / attack_count if attack_count > 0 else 0
            
            print(f"\n--- Imbalance Analysis ---")
            print(f"Benign traffic: {benign_count:,} samples ({benign_percentage:.1f}%)")
            print(f"Attack traffic: {attack_count:,} samples ({attack_percentage:.1f}%)")
            print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
            
            return {
                'benign_count': benign_count,
                'attack_count': attack_count, 
                'benign_percentage': benign_percentage,
                'attack_percentage': attack_percentage,
                'imbalance_ratio': imbalance_ratio,
                'total_samples': len(df),
                'total_features': df.shape[1] - 1,  # excluding label
                'class_details': class_distribution.to_dict()
            }
        
        return {}
    
    def generate_summary_report(self):
        """Generate comprehensive summary matching dissertation section"""
        print("\n" + "="*70)
        print("CIC-IDS-2017 DATASET SUMMARY (Section 3.2.1)")
        print("="*70)
        
        # Raw statistics
        print("\n--- Table 3.1: Raw Dataset Characteristics ---")
        print(f"{'File':<45} {'Rows':>10} {'Missing':>8} {'Infinite':>8} {'Duplicates':>10}")
        print("-" * 85)
        
        for filename, stats in self.raw_stats.items():
            if filename != 'TOTAL':
                print(f"{filename:<45} {stats['Rows']:>10,} {stats['Missing Values']:>8} "
                      f"{stats['Infinite Values']:>8} {stats['Duplicates']:>10}")
        
        # Totals
        total_stats = self.raw_stats['TOTAL']
        print("-" * 85)
        print(f"{'TOTAL':<45} {total_stats['Rows']:>10,} {total_stats['Missing Values']:>8} "
              f"{total_stats['Infinite Values']:>8} {total_stats['Duplicates']:>10}")
        
        # Consolidated analysis
        if self.consolidated_data is not None:
            print(f"\n--- Consolidated Dataset ---")
            print(f"Total samples: {len(self.consolidated_data):,}")
            print(f"Total features: {self.consolidated_data.shape[1] - 1} flow-based features + 1 label")
            
            # Class analysis
            class_info = self.analyze_class_distribution(self.consolidated_data)
            if class_info:
                print(f"\n--- Class Information ---")
                print(f"Benign vs Attack ratio: {class_info['imbalance_ratio']:.2f}:1")
                print(f"Attack instances: {class_info['attack_count']:,} across multiple categories")
                print(f"Number of attack types: {len(class_info['class_details']) - 1}")  # excluding benign
    
    def plot_attack_distribution(self, df: pd.DataFrame, save_path: str = None):
        """
        Generate attack distribution plot (Figure 3.2 equivalent)
        """
        try:
            # Clean column names
            df.columns = df.columns.str.strip()
            label_column = 'Label'
            
            plt.figure(figsize=(12, 8))
            attack_counts = df[label_column].value_counts()
            
            # Filter out benign traffic for attack-only visualization
            benign_keywords = ['BENIGN', 'Benign', 'Normal']
            attack_counts = attack_counts[~attack_counts.index.astype(str).str.contains('|'.join(benign_keywords), case=False, na=False)]
            
            # Create bar plot
            ax = attack_counts.plot(kind='bar', color='steelblue', alpha=0.8)
            plt.title('Figure 3.2: Attack Type Frequency Distribution', fontsize=14, fontweight='bold')
            plt.xlabel('Attack Type', fontsize=12)
            plt.ylabel('Number of Samples', fontsize=12)
            plt.xticks(rotation=45, ha='right')
            
            # Add value labels on bars
            for i, v in enumerate(attack_counts):
                ax.text(i, v + 1000, f'{v:,}', ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✓ Attack distribution plot saved to: {save_path}")
            
            plt.show()
            
        except Exception as e:
            print(f"❌ Could not generate attack distribution plot: {e}")

def main():
    """Main execution function"""
    print("CIC-IDS-2017 Data Loader for Zero-Day Attack Detection Research")
    print("Fixed Version - Handles column formatting issues\n")
    
    # Initialize loader
    loader = CICIDS2017Loader()
    
    # Step 1: Validate dataset access
    if not loader.validate_dataset_access():
        return
    
    # Step 2: Load and analyze raw dataset (Table 3.1)
    raw_stats = loader.load_and_analyze_raw_dataset()
    
    # Step 3: Consolidate dataset
    consolidated_df = loader.consolidate_dataset()
    
    # Step 4: Analyze class distribution
    class_info = loader.analyze_class_distribution(consolidated_df)
    
    # Step 5: Generate comprehensive report
    loader.generate_summary_report()
    
    # Step 6: Generate visualization (optional)
    if class_info and class_info.get('attack_count', 0) > 0:
        loader.plot_attack_distribution(consolidated_df, 'attack_distribution.png')
    
    print(f"\n✓ Data loading and analysis completed successfully!")
    print(f"✓ Dataset ready for HPDML model evaluation")
    
    return loader, consolidated_df

if __name__ == "__main__":
    loader, data = main()