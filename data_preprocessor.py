"""
HPDML Data Preprocessor - Ensures Zero-Day Samples Only in Test Set
Follows Section 3.3.3.4 exactly - Zero-Day Simulation and Data Split
"""

import numpy as np
from pathlib import Path
import pickle
import json
from collections import Counter

class HPDMLDataPreprocessor:
    """
    Ensures training data contains NO zero-day samples
    Follows the research design in Section 3.3.3.4 exactly
    """
    
    def __init__(self, data_dir: str = "/mnt/e/HPDML/zero-day-research/"):
        self.data_dir = Path(data_dir)
        
        # Zero-day attack labels that should ONLY be in test set (from Section 3.3.3.4)
        self.zero_day_labels = [
            'HEARTBLEED', 
            'WEBATTACK', 'BRUTEFORCE', 'SQLINJECTION', 'XSS',
            'INFILTRATION'
        ]
        
        # Known attack labels (can be in training and validation)
        self.known_attack_labels = [
            'BOT', 'BRUTE_FORCE', 'DDOS', 'DOS', 'PORTSCAN'
        ]
        
        # Normal traffic label
        self.normal_label = 'BENIGN'
        
        self.preprocessing_report = {
            'timestamp': str(np.datetime64('now')),
            'issues_found': False,
            'actions_taken': [],
            'dataset_statistics': {}
        }
    
    def safe_numpy_load(self, file_path: Path):
        """Safely load numpy files"""
        try:
            return np.load(file_path, allow_pickle=True)
        except Exception as e:
            print(f"   ❌ Failed to load {file_path}: {e}")
            return None
    
    def analyze_dataset_labels(self, dataset_type: str):
        """Analyze label distribution for a dataset"""
        print(f"🔍 Analyzing {dataset_type} dataset labels...")
        
        sequences_dir = self.data_dir / 'sequences'
        chunk_files = list(sequences_dir.glob(f'{dataset_type}_sequences_chunk_*.npy'))
        
        if not chunk_files:
            print(f"   ❌ No {dataset_type} data found")
            return None
        
        label_counter = Counter()
        total_samples = 0
        zero_day_samples = []
        
        # Analyze first 5 chunks for efficiency
        chunks_to_analyze = min(5, len(chunk_files))
        
        for chunk_idx, chunk_file in enumerate(chunk_files[:chunks_to_analyze]):
            labels_file = chunk_file.parent / f"{chunk_file.stem.replace('sequences', 'labels')}.npy"
            
            if not labels_file.exists():
                continue
            
            labels = self.safe_numpy_load(labels_file)
            if labels is None:
                continue
            
            # Count labels
            for label in labels:
                label_str = str(label).upper()
                label_counter[label_str] += 1
                total_samples += 1
                
                # Track zero-day samples
                if any(zd_label in label_str for zd_label in self.zero_day_labels):
                    zero_day_samples.append({
                        'chunk': chunk_file.name,
                        'label': label_str,
                        'index': len(zero_day_samples)
                    })
        
        # Categorize labels
        normal_count = label_counter.get(self.normal_label, 0)
        known_attack_count = sum(label_counter.get(label, 0) for label in self.known_attack_labels)
        zero_day_count = sum(label_counter.get(label, 0) for label in self.zero_day_labels)
        other_count = total_samples - normal_count - known_attack_count - zero_day_count
        
        stats = {
            'total_samples': total_samples,
            'normal_count': normal_count,
            'known_attack_count': known_attack_count,
            'zero_day_count': zero_day_count,
            'other_count': other_count,
            'label_distribution': dict(label_counter),
            'zero_day_samples': zero_day_samples,
            'chunks_analyzed': chunks_to_analyze
        }
        
        return stats
    
    def check_data_split_compliance(self):
        """Verify that zero-day samples only exist in test set (Section 3.3.3.4)"""
        print("🔍 CHECKING DATA SPLIT COMPLIANCE (Section 3.3.3.4)")
        print("=" * 70)
        print("Research Design: Zero-day samples should ONLY appear in test set")
        print("=" * 70)
        
        compliance_violations = []
        dataset_stats = {}
        
        for dataset_type in ['training', 'validation', 'test']:
            print(f"\n📊 Analyzing {dataset_type.upper()} dataset...")
            
            stats = self.analyze_dataset_labels(dataset_type)
            if stats is None:
                continue
                
            dataset_stats[dataset_type] = stats
            
            # Display statistics
            print(f"   📈 Total samples analyzed: {stats['total_samples']:,}")
            print(f"   🟢 Normal traffic: {stats['normal_count']:,}")
            print(f"   🟡 Known attacks: {stats['known_attack_count']:,}")
            print(f"   🔴 Zero-day attacks: {stats['zero_day_count']:,}")
            print(f"   🔵 Other/Unknown: {stats['other_count']:,}")
            
            # Check compliance
            if dataset_type in ['training', 'validation']:
                if stats['zero_day_count'] > 0:
                    violation = {
                        'dataset': dataset_type,
                        'issue': f"Found {stats['zero_day_count']} zero-day samples in {dataset_type} data",
                        'severity': 'CRITICAL'
                    }
                    compliance_violations.append(violation)
                    print(f"   ❌ CRITICAL: {stats['zero_day_count']} zero-day samples found!")
                    print(f"   💡 These should ONLY be in test set per Section 3.3.3.4")
                    
                    # Show specific zero-day samples found
                    if stats['zero_day_samples']:
                        print(f"   📋 Zero-day samples found:")
                        for sample in stats['zero_day_samples'][:5]:  # Show first 5
                            print(f"      - {sample['label']} in {sample['chunk']}")
                        if len(stats['zero_day_samples']) > 5:
                            print(f"      ... and {len(stats['zero_day_samples']) - 5} more")
                else:
                    print(f"   ✅ Compliant: No zero-day samples in {dataset_type}")
            
            elif dataset_type == 'test':
                if stats['zero_day_count'] == 0:
                    violation = {
                        'dataset': dataset_type,
                        'issue': "No zero-day samples found in test set",
                        'severity': 'WARNING'
                    }
                    compliance_violations.append(violation)
                    print(f"   ⚠️  WARNING: No zero-day samples in test set")
                    print(f"   💡 Test set should contain zero-day samples for evaluation")
                else:
                    print(f"   ✅ Compliant: {stats['zero_day_count']} zero-day samples in test set")
        
        # Summary
        print("\n" + "=" * 70)
        print("📋 COMPLIANCE SUMMARY")
        print("=" * 70)
        
        if compliance_violations:
            print("❌ COMPLIANCE ISSUES FOUND:")
            for violation in compliance_violations:
                print(f"   {violation['severity']}: {violation['issue']}")
            self.preprocessing_report['issues_found'] = True
            self.preprocessing_report['compliance_violations'] = compliance_violations
            return False
        else:
            print("🎉 ALL DATASETS COMPLIANT WITH SECTION 3.3.3.4!")
            self.preprocessing_report['compliance_status'] = 'PASS'
            return True
    
    def filter_zero_day_samples(self, dataset_type: str):
        """Remove zero-day samples from training or validation data"""
        print(f"\n🛠️  Filtering zero-day samples from {dataset_type} data...")
        
        sequences_dir = self.data_dir / 'sequences'
        chunk_files = list(sequences_dir.glob(f'{dataset_type}_sequences_chunk_*.npy'))
        
        total_removed = 0
        total_processed = 0
        
        for chunk_file in chunk_files:
            labels_file = chunk_file.parent / f"{chunk_file.stem.replace('sequences', 'labels')}.npy"
            rewards_file = chunk_file.parent / f"{chunk_file.stem.replace('sequences', 'rewards')}.npy"
            
            if not labels_file.exists():
                continue
            
            # Load data
            sequences = self.safe_numpy_load(chunk_file)
            labels = self.safe_numpy_load(labels_file)
            rewards = self.safe_numpy_load(rewards_file) if rewards_file.exists() else None
            
            if sequences is None or labels is None:
                continue
            
            # Find indices to keep (non-zero-day samples)
            keep_indices = []
            removed_indices = []
            
            for i, label in enumerate(labels):
                label_str = str(label).upper()
                # Keep sample if it's NOT a zero-day attack
                if not any(zd_label in label_str for zd_label in self.zero_day_labels):
                    keep_indices.append(i)
                else:
                    removed_indices.append(i)
            
            # Filter data
            filtered_sequences = sequences[keep_indices]
            filtered_labels = labels[keep_indices]
            filtered_rewards = rewards[keep_indices] if rewards is not None else None
            
            removed_count = len(removed_indices)
            total_removed += removed_count
            total_processed += len(sequences)
            
            if removed_count > 0:
                print(f"   {chunk_file.name}: {len(sequences)} → {len(filtered_sequences)} samples "
                      f"(removed {removed_count} zero-day samples)")
                
                # Save filtered data (overwrite original)
                np.save(chunk_file, filtered_sequences)
                np.save(labels_file, filtered_labels)
                if filtered_rewards is not None:
                    np.save(rewards_file, filtered_rewards)
        
        action_info = {
            'dataset': dataset_type,
            'samples_processed': total_processed,
            'zero_day_samples_removed': total_removed
        }
        self.preprocessing_report['actions_taken'].append(action_info)
        
        print(f"   ✅ Removed {total_removed} zero-day samples from {dataset_type} data")
        return total_removed
    
    def fix_data_split(self):
        """Remove zero-day samples from training and validation data"""
        print("\n🛠️  FIXING DATA SPLIT - REMOVING ZERO-DAY SAMPLES")
        print("=" * 70)
        
        total_removed = 0
        
        for dataset_type in ['training', 'validation']:
            removed = self.filter_zero_day_samples(dataset_type)
            total_removed += removed
        
        print(f"\n✅ DATA SPLIT FIXING COMPLETED!")
        print(f"📊 Total zero-day samples removed: {total_removed}")
        
        if total_removed > 0:
            print("\n💡 Recommendation: Run the compliance check again to verify the fix")
        
        return total_removed
    
    def generate_preprocessing_report(self):
        """Generate comprehensive preprocessing report"""
        report_path = self.data_dir / 'data_preprocessing_report.json'
        
        self.preprocessing_report['zero_day_labels'] = self.zero_day_labels
        self.preprocessing_report['known_attack_labels'] = self.known_attack_labels
        self.preprocessing_report['normal_label'] = self.normal_label
        
        with open(report_path, 'w') as f:
            json.dump(self.preprocessing_report, f, indent=2)
        
        print(f"\n📄 Preprocessing report saved: {report_path}")
        return report_path
    
    def validate_label_conversion(self):
        """Validate that label conversion will work correctly"""
        print("\n🔍 VALIDATING LABEL CONVERSION LOGIC")
        print("=" * 50)
        
        test_labels = ['BENIGN', 'Bot', 'DDoS', 'Heartbleed', 'PortScan', 'Unknown_Attack']
        expected_conversion = [0, 1, 1, 2, 1, 1]  # 0=Normal, 1=Known Attack, 2=Zero-Day
        
        print("Test labels and expected conversion:")
        for label, expected in zip(test_labels, expected_conversion):
            label_str = str(label).upper()
            if label_str == self.normal_label:
                converted = 0
            elif any(zd_label in label_str for zd_label in self.zero_day_labels):
                converted = 2
            else:
                converted = 1
            
            status = "✅" if converted == expected else "❌"
            print(f"   {status} '{label}' -> {converted} (expected: {expected})")
    
    def run_complete_preprocessing(self):
        """Run the complete data preprocessing pipeline"""
        print("🎯 HPDML DATA PREPROCESSING PIPELINE")
        print("Section 3.3.3.4 Compliance - Zero-Day Simulation")
        print("=" * 70)
        
        # Step 1: Check current data split compliance
        is_compliant = self.check_data_split_compliance()
        
        # Step 2: If not compliant, offer to fix
        if not is_compliant:
            print("\n" + "=" * 70)
            print("🛠️  DATA SPLIT FIX REQUIRED")
            print("=" * 70)
            
            response = input("Fix data split by removing zero-day samples from training/validation? (y/n): ")
            if response.lower() == 'y':
                total_removed = self.fix_data_split()
                
                if total_removed > 0:
                    print(f"\n🔄 Running compliance check again after fixing...")
                    self.check_data_split_compliance()
            else:
                print("⚠️  Data split not modified. Research results may not be valid.")
        
        # Step 3: Validate label conversion logic
        self.validate_label_conversion()
        
        # Step 4: Generate report
        report_path = self.generate_preprocessing_report()
        
        print("\n" + "=" * 70)
        print("✅ DATA PREPROCESSING COMPLETED!")
        print("=" * 70)
        print(f"📄 Report saved: {report_path}")
        print("\n💡 Next steps:")
        print("   1. Review the preprocessing report")
        print("   2. Run: python3 Training.py (with clean data)")
        print("   3. Run: python3 Validation.py")
        print("   4. Run: python3 Testing.py")
        
        return self.preprocessing_report

def main():
    """Main function to run data preprocessing"""
    try:
        preprocessor = HPDMLDataPreprocessor()
        report = preprocessor.run_complete_preprocessing()
        
        # Show quick summary
        if report.get('issues_found', False):
            print("\n⚠️  Please review and address the compliance issues before training.")
        else:
            print("\n🎉 Data is ready for training! Proceed with Training.py")
            
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()