"""
CIC-IDS-2017 Data Cleaner for Zero-Day Attack Detection
Implements Section 3.2.2.1: Dataset Cleaning Pipeline
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import re
from typing import Dict, Tuple, List

class CICIDS2017Cleaner:
    """
    Implements rigorous data cleaning pipeline for CIC-IDS-2017 dataset
    as described in dissertation Section 3.2.2.1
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
        self.cleaned_stats = {}
        self.cleaned_data = None
        
    def _calculate_raw_totals(self, raw_stats: Dict) -> Dict:
        """Calculate total statistics for raw dataset"""
        total_rows = sum(stats['Rows'] for stats in raw_stats.values())
        total_missing = sum(stats['Missing Values'] for stats in raw_stats.values())
        total_infinite = sum(stats['Infinite Values'] for stats in raw_stats.values())
        total_duplicates = sum(stats['Duplicates'] for stats in raw_stats.values())
        
        return {
            'Rows': total_rows,
            'Missing Values': total_missing,
            'Infinite Values': total_infinite,
            'Duplicates': total_duplicates
        }
    
    def load_raw_dataset(self) -> Dict:
        """Load and analyze raw dataset before cleaning"""
        print("=== Loading Raw Dataset for Cleaning ===")
        
        raw_stats = {}
        all_dataframes = []
        
        for day, filename in self.files.items():
            file_path = self.dataset_path / filename
            print(f"Loading {filename}...")
            
            # Load data
            df = pd.read_csv(file_path, low_memory=False)
            
            # Calculate pre-cleaning statistics
            raw_stats[filename] = {
                'Rows': len(df),
                'Missing Values': df.isnull().sum().sum(),
                'Infinite Values': self._count_infinite_values(df),
                'Duplicates': df.duplicated().sum()
            }
            
            # Add source identifier and store
            df['source_file'] = filename
            all_dataframes.append(df)
            
            print(f"  Before cleaning: {len(df):,} rows, {raw_stats[filename]['Missing Values']} missing, "
                  f"{raw_stats[filename]['Infinite Values']} infinite, {raw_stats[filename]['Duplicates']} duplicates")
        
        # Consolidate and calculate totals
        consolidated = pd.concat(all_dataframes, ignore_index=True)
        raw_stats['TOTAL'] = self._calculate_raw_totals(raw_stats)
        
        self.raw_stats = raw_stats
        self.cleaned_data = consolidated
        
        return raw_stats
    
    def _count_infinite_values(self, df: pd.DataFrame) -> int:
        """Count infinite values in numeric columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return 0
        return np.isinf(df[numeric_cols]).sum().sum()
    
    def _remove_whitespace_and_nonprintable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 1: Strip extra whitespace and non-printable characters from string fields
        to prevent parsing errors
        """
        print("  Removing whitespace and non-printable characters...")
        
        # Clean string columns
        string_columns = df.select_dtypes(include=['object']).columns
        
        for col in string_columns:
            if col != 'source_file':  # Don't clean our source identifier
                # Remove extra whitespace
                df[col] = df[col].astype(str).str.strip()
                # Remove non-printable characters
                df[col] = df[col].apply(lambda x: re.sub(r'[^\x20-\x7E]', '', x) if pd.notna(x) else x)
        
        return df
    
    def _drop_high_null_columns(self, df: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
        """
        Step 2: Drop columns with more than threshold (70%) null values
        to maintain feature reliability
        """
        print("  Dropping columns with >70% null values...")
        
        original_columns = df.shape[1]
        null_percentages = df.isnull().sum() / len(df)
        
        # Identify columns to drop
        columns_to_drop = null_percentages[null_percentages > threshold].index.tolist()
        
        if columns_to_drop:
            print(f"    Dropping {len(columns_to_drop)} columns: {columns_to_drop}")
            df = df.drop(columns=columns_to_drop)
        else:
            print("    No columns exceeded 70% null threshold")
        
        print(f"    Columns: {original_columns} → {df.shape[1]}")
        return df
    
    def _impute_missing_and_infinite_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 3: Impute remaining null and infinite values using median
        Robust measure resistant to outliers common in network data
        """
        print("  Imputing missing and infinite values with median...")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if col != 'source_file':
                # Handle infinite values first
                if np.isinf(df[col]).any():
                    infinite_mask = np.isinf(df[col])
                    df.loc[infinite_mask, col] = np.nan
                    print(f"    Replaced {infinite_mask.sum()} infinite values in {col}")
                
                # Handle missing values with median
                if df[col].isnull().any():
                    median_val = df[col].median()
                    null_count = df[col].isnull().sum()
                    df[col] = df[col].fillna(median_val)
                    print(f"    Imputed {null_count} missing values in {col} with median: {median_val:.4f}")
        
        return df
    
    def _remove_duplicate_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 4: Remove all exact duplicate rows to prevent model bias
        towards over-represented patterns
        """
        print("  Removing duplicate rows...")
        
        initial_rows = len(df)
        duplicates = df.duplicated().sum()
        
        if duplicates > 0:
            df = df.drop_duplicates()
            print(f"    Removed {duplicates} duplicate rows")
            print(f"    Rows: {initial_rows:,} → {len(df):,}")
        else:
            print("    No duplicate rows found")
        
        return df
    
    def _reset_dataframe_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Step 5: Reset DataFrame index for consistent and continuous indexing
        after row removal
        """
        print("  Resetting DataFrame index...")
        df = df.reset_index(drop=True)
        return df
    
    def clean_dataset(self) -> pd.DataFrame:
        """
        Implement the complete rigorous data cleaning pipeline
        Returns refined, high-integrity dataset
        """
        print("\n" + "="*70)
        print("IMPLEMENTING DATA CLEANING PIPELINE (Section 3.2.2.1)")
        print("="*70)
        
        if self.cleaned_data is None:
            self.load_raw_dataset()
        
        original_shape = self.cleaned_data.shape
        print(f"\nStarting cleaning pipeline on {original_shape[0]:,} rows, {original_shape[1]} columns")
        
        # Step 1: Remove whitespace and non-printable characters
        self.cleaned_data = self._remove_whitespace_and_nonprintable(self.cleaned_data)
        
        # Step 2: Drop high null columns
        self.cleaned_data = self._drop_high_null_columns(self.cleaned_data)
        
        # Step 3: Impute missing and infinite values
        self.cleaned_data = self._impute_missing_and_infinite_values(self.cleaned_data)
        
        # Step 4: Remove duplicate rows
        self.cleaned_data = self._remove_duplicate_rows(self.cleaned_data)
        
        # Step 5: Reset index
        self.cleaned_data = self._reset_dataframe_index(self.cleaned_data)
        
        final_shape = self.cleaned_data.shape
        print(f"\n✓ Cleaning completed: {final_shape[0]:,} rows, {final_shape[1]} columns")
        print(f"✓ Rows removed: {original_shape[0] - final_shape[0]:,}")
        print(f"✓ Columns removed: {original_shape[1] - final_shape[1]}")
        
        return self.cleaned_data
    
    def analyze_cleaned_dataset(self) -> Dict:
        """Analyze cleaned dataset and generate Table 3.2 statistics"""
        print("\n=== Analyzing Cleaned Dataset ===")
        
        if self.cleaned_data is None:
            print("❌ No cleaned data available. Run clean_dataset() first.")
            return {}
        
        cleaned_stats = {}
        
        # Analyze each source file separately
        for day, filename in self.files.items():
            file_data = self.cleaned_data[self.cleaned_data['source_file'] == filename]
            
            cleaned_stats[filename] = {
                'Rows': len(file_data),
                'Missing Values': file_data.isnull().sum().sum(),
                'Infinite Values': self._count_infinite_values(file_data),
                'Duplicates': file_data.duplicated().sum()
            }
            
            print(f"{filename}: {len(file_data):,} rows, "
                  f"{cleaned_stats[filename]['Missing Values']} missing, "
                  f"{cleaned_stats[filename]['Infinite Values']} infinite, "
                  f"{cleaned_stats[filename]['Duplicates']} duplicates")
        
        # Total statistics
        total_stats = {
            'Rows': len(self.cleaned_data),
            'Missing Values': self.cleaned_data.isnull().sum().sum(),
            'Infinite Values': self._count_infinite_values(self.cleaned_data),
            'Duplicates': self.cleaned_data.duplicated().sum()
        }
        cleaned_stats['TOTAL'] = total_stats
        
        self.cleaned_stats = cleaned_stats
        return cleaned_stats
    
    def generate_cleaning_report(self):
        """Generate comprehensive cleaning report matching Table 3.2"""
        print("\n" + "="*70)
        print("CLEANED DATASET SUMMARY (Table 3.2)")
        print("="*70)
        
        # Table 3.2 format
        print(f"\n{'File':<55} {'Rows':>10} {'Missing':>8} {'Infinite':>8} {'Duplicates':>10}")
        print("-" * 95)
        
        for filename, stats in self.cleaned_stats.items():
            if filename != 'TOTAL':
                # Format filename to match Table 3.2
                short_name = filename.replace('.pcap_ISCX.csv', '').replace('Thursday-WorkingHours-', 'Thursday-')
                short_name = short_name.replace('Friday-WorkingHours-', 'Friday-')
                
                print(f"{short_name:<55} {stats['Rows']:>10,} {stats['Missing Values']:>8} "
                      f"{stats['Infinite Values']:>8} {stats['Duplicates']:>10}")
        
        # Totals
        total_stats = self.cleaned_stats['TOTAL']
        print("-" * 95)
        print(f"{'TOTAL':<55} {total_stats['Rows']:>10,} {total_stats['Missing Values']:>8} "
              f"{total_stats['Infinite Values']:>8} {total_stats['Duplicates']:>10}")
        
        # Cleaning effectiveness summary
        if 'TOTAL' in self.raw_stats:
            print(f"\n--- Cleaning Effectiveness ---")
            print(f"Total rows removed: {self.raw_stats['TOTAL']['Rows'] - total_stats['Rows']:,}")
            print(f"Missing values resolved: {self.raw_stats['TOTAL']['Missing Values'] - total_stats['Missing Values']}")
            print(f"Infinite values resolved: {self.raw_stats['TOTAL']['Infinite Values'] - total_stats['Infinite Values']}")
            print(f"Duplicates removed: {self.raw_stats['TOTAL']['Duplicates'] - total_stats['Duplicates']}")
    
    def save_cleaned_dataset(self, output_path: str = "cleaned_dataset.csv"):
        """Save the cleaned dataset for future use"""
        if self.cleaned_data is not None:
            self.cleaned_data.to_csv(output_path, index=False)
            print(f"\n✓ Cleaned dataset saved to: {output_path}")
            print(f"✓ File size: {os.path.getsize(output_path) / (1024**3):.2f} GB")
        else:
            print("❌ No cleaned data to save")

def main():
    """Main execution function"""
    print("CIC-IDS-2017 Data Cleaner for Zero-Day Attack Detection")
    print("Implementation of Section 3.2.2.1: Dataset Cleaning Pipeline\n")
    
    # Initialize cleaner
    cleaner = CICIDS2017Cleaner()
    
    # Step 1: Load raw dataset
    raw_stats = cleaner.load_raw_dataset()
    
    # Step 2: Execute cleaning pipeline
    cleaned_data = cleaner.clean_dataset()
    
    # Step 3: Analyze cleaned dataset
    cleaned_stats = cleaner.analyze_cleaned_dataset()
    
    # Step 4: Generate Table 3.2 report
    cleaner.generate_cleaning_report()
    
    # Step 5: Save cleaned data
    cleaner.save_cleaned_dataset("cleaned_cicids2017.csv")
    
    print(f"\n✓ Data cleaning pipeline completed successfully!")
    print(f"✓ Dataset ready for feature engineering phase")
    
    return cleaner, cleaned_data

if __name__ == "__main__":
    cleaner, cleaned_data = main()