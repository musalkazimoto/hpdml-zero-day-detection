"""
HPDML Testing Pipeline - FIXED VERSION
Uses correct sequences and proper data loading
"""

import torch
import numpy as np
import json
from pathlib import Path
import pickle
import gc
from Training import HybridHPDML
import torch.nn.functional as F
from typing import Dict
import time

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class HPDMLTester:
    def __init__(self, data_dir: str = "/mnt/e/HPDML/zero-day-research/"):
        self.data_dir = Path(data_dir)
    
    def safe_numpy_load(self, file_path: Path):
        """Load numpy file with memory mapping"""
        try:
            return np.load(file_path, allow_pickle=True, mmap_mode='r')
        except Exception as e:
            print(f"Failed to load {file_path}: {e}")
            return None
    
    def extract_numeric_features(self, sequences_chunk):
        """Extract numeric features efficiently"""
        if sequences_chunk is None:
            return None
        
        try:
            # Already numeric from sequencer, just ensure correct type
            numeric_sequences = sequences_chunk.astype(np.float32)
            return numeric_sequences
        except Exception as e:
            print(f"Error converting sequences: {e}")
            return None
    
    def convert_categories_to_numeric(self, categories_chunk):
        """Convert category strings to numeric labels - 3 CLASSES for testing"""
        if categories_chunk is None:
            return None
        
        numeric_labels = []
        for category in categories_chunk:
            category_str = str(category).strip()
            if category_str == 'Normal':
                numeric_labels.append(0)
            elif category_str == 'Known Attack':
                numeric_labels.append(1)
            elif category_str == 'Zero-Day':
                numeric_labels.append(2)
            else:
                # Default to Normal for unknown categories
                numeric_labels.append(0)
        
        return np.array(numeric_labels, dtype=np.int64)
    
    def load_graph_data(self, dataset_type: str):
        """Load graph data"""
        graph_path = self.data_dir / 'graphs' / f'{dataset_type}_graph_data.pkl'
        try:
            with open(graph_path, 'rb') as f:
                graph_data = pickle.load(f)
            node_features = torch.tensor(graph_data['node_features'], dtype=torch.float32).to(device)
            print(f"✅ Loaded {dataset_type} graph: {node_features.shape[0]} nodes")
            return node_features
        except Exception as e:
            print(f"Failed to load {dataset_type} graph: {e}")
            return torch.randn(200, 52).to(device)
    
    def get_sequence_files(self, dataset_type: str):
        """FIXED: Get sequences from correct directory"""
        sequences_dir = self.data_dir / 'table3_compliant_sequences_52'
        
        if not sequences_dir.exists():
            print(f"Sequences directory not found: {sequences_dir}")
            sequences_dir = self.data_dir / 'sequences'
        
        sequence_file = sequences_dir / f'{dataset_type}_sequences.npy'
        categories_file = sequences_dir / f'{dataset_type}_categories.npy'
        
        if sequence_file.exists() and categories_file.exists():
            print(f"✅ Found sequences for {dataset_type}")
            return [(sequence_file, categories_file)]
        else:
            print(f"❌ Sequence files not found for {dataset_type}")
            return []
    
    def compute_basic_metrics(self, predictions, true_labels):
        """Compute basic metrics without external dependencies"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        accuracy = accuracy_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(true_labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(true_labels, predictions, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, predictions)
        
        # Per-class metrics
        unique_classes = np.unique(true_labels)
        per_class_metrics = {}
        
        for class_id in unique_classes:
            class_mask = true_labels == class_id
            if np.sum(class_mask) > 0:
                class_accuracy = (predictions[class_mask] == true_labels[class_mask]).mean()
                per_class_metrics[class_id] = {
                    'accuracy': class_accuracy,
                    'samples': np.sum(class_mask)
                }
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'per_class_metrics': per_class_metrics,
            'total_samples': len(true_labels)
        }
    
    def test_model_comprehensive(self, model_path: str = 'best_model.pth', dataset_type: str = 'test'):
        """Comprehensive testing with basic metrics"""
        print(f"🧪 Testing model: {model_path}")
        print("=" * 70)
        
        # Load model
        if not Path(model_path).exists():
            print(f"❌ Model file {model_path} not found")
            # Try to find any available model
            possible_models = ['best_model.pth', 'final_model.pth', 'model_episode_0.pth']
            for pm in possible_models:
                if Path(pm).exists():
                    model_path = pm
                    print(f"🔄 Using available model: {model_path}")
                    break
            else:
                print("❌ No trained model found. Please train a model first.")
                return None
        
        print(f"📥 Loading model: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        model = HybridHPDML()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        # Load test data
        graph_nodes = self.load_graph_data(dataset_type)
        all_predictions = []
        all_true_labels = []
        
        sequence_files = self.get_sequence_files(dataset_type)
        
        print(f"📊 Testing on {dataset_type} dataset...")
        print("🔍 Collecting predictions...")
        
        start_time = time.time()
        total_samples = 0
        
        with torch.no_grad():
            for sequence_file, categories_file in sequence_files:
                print(f"  Processing {sequence_file.name}")
                
                # Load sequences and categories
                sequences = self.safe_numpy_load(sequence_file)
                categories = self.safe_numpy_load(categories_file)
                
                if sequences is None or categories is None:
                    continue
                
                numeric_labels = self.convert_categories_to_numeric(categories)
                numeric_sequences = self.extract_numeric_features(sequences)
                
                if numeric_sequences is None:
                    continue
                
                # Show dataset statistics
                unique, counts = np.unique(numeric_labels, return_counts=True)
                label_dist = dict(zip(unique, counts))
                print(f"    Samples: {len(numeric_labels):,}, "
                      f"Normal: {label_dist.get(0, 0):,}, "
                      f"Known Attack: {label_dist.get(1, 0):,}, "
                      f"Zero-Day: {label_dist.get(2, 0):,}")
                
                # Process in batches
                batch_size = 32
                for start_idx in range(0, len(numeric_sequences), batch_size):
                    end_idx = min(start_idx + batch_size, len(numeric_sequences))
                    
                    sequences_batch = numeric_sequences[start_idx:end_idx]
                    labels_batch = numeric_labels[start_idx:end_idx]
                    
                    sequences_tensor = torch.tensor(sequences_batch, dtype=torch.float32).to(device)
                    
                    # Get predictions
                    q_values, classification_logits = model(
                        sequences_tensor, 
                        graph_nodes.unsqueeze(0).repeat(len(sequences_batch), 1, 1)
                    )
                    
                    # Training model outputs 2 classes, but test has 3 classes
                    # This is expected - Zero-Day will be misclassified
                    predictions = torch.argmax(classification_logits, dim=1).cpu().numpy()
                    
                    all_predictions.extend(predictions)
                    all_true_labels.extend(labels_batch)
                    total_samples += len(labels_batch)
                    
                    del sequences_tensor
                    gc.collect()
                
                del sequences, numeric_sequences, categories, numeric_labels
                gc.collect()
        
        test_time = time.time() - start_time
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_true_labels = np.array(all_true_labels)
        
        print(f"✅ Collected {total_samples:,} total samples for evaluation")
        print(f"⏱️  Testing time: {test_time:.2f}s")
        
        # Compute basic metrics
        print("\n📈 Computing metrics...")
        test_metrics = self.compute_basic_metrics(all_predictions, all_true_labels)
        test_metrics['test_time'] = test_time
        
        return test_metrics
    
    def display_comprehensive_metrics(self, metrics: Dict):
        """Display all metrics in a comprehensive format"""
        print("\n" + "="*80)
        print("🎯 COMPREHENSIVE TEST RESULTS")
        print("="*80)
        
        # Core Metrics
        print("\n📊 CORE PERFORMANCE METRICS:")
        print("-" * 50)
        print(f"🎯 Accuracy:       {metrics['accuracy']:.4f}")
        print(f"🎯 Precision:      {metrics['precision']:.4f}")
        print(f"🎯 Recall:         {metrics['recall']:.4f}")
        print(f"🎯 F1-Score:       {metrics['f1_score']:.4f}")
        print(f"⏱️  Testing Time:   {metrics['test_time']:.2f}s")
        print(f"📊 Total Samples:  {metrics['total_samples']:,}")
        
        # Per-class metrics
        print("\n🔍 PER-CLASS PERFORMANCE:")
        print("-" * 40)
        per_class = metrics['per_class_metrics']
        
        class_names = {0: 'Normal', 1: 'Known Attack', 2: 'Zero-Day'}
        for class_id, class_metrics in per_class.items():
            class_name = class_names.get(class_id, f'Class_{class_id}')
            print(f"   {class_name:<15} - Accuracy: {class_metrics['accuracy']:.4f}, "
                  f"Samples: {class_metrics['samples']:,}")
        
        # Confusion Matrix
        print(f"\n📋 CONFUSION MATRIX:")
        print("-" * 30)
        cm = metrics['confusion_matrix']
        for i, row in enumerate(cm):
            class_name = class_names.get(i, f'Class_{i}')
            print(f"   {class_name:<15}: {row}")
        
        # Performance Interpretation
        print(f"\n📈 PERFORMANCE ASSESSMENT:")
        print("-" * 30)
        accuracy = metrics['accuracy']
        if accuracy >= 0.90:
            assessment = "🎉 EXCELLENT"
        elif accuracy >= 0.85:
            assessment = "✅ VERY GOOD"
        elif accuracy >= 0.80:
            assessment = "👍 GOOD"
        elif accuracy >= 0.75:
            assessment = "⚠️  ACCEPTABLE"
        else:
            assessment = "❌ NEEDS IMPROVEMENT"
        
        print(f"   Overall: {assessment}")
        
        # Zero-Day Performance Note
        if 2 in per_class:
            zd_accuracy = per_class[2]['accuracy']
            print(f"   Note: Zero-Day accuracy is {zd_accuracy:.4f} (expected to be lower since model was trained on 2 classes only)")
    
    def save_test_results(self, metrics: Dict, output_file: str = 'test_results.json'):
        """Save test results to JSON file"""
        results = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'metrics': metrics,
            'model_info': {
                'classes_trained': 2,
                'classes_tested': 3,
                'note': 'Model was trained on 2 classes (Normal, Known Attack) but tested on 3 classes (including Zero-Day)'
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Test results saved to: {output_file}")
        return output_file
    
    def run_comprehensive_test(self):
        """Run complete testing pipeline"""
        print("🎯 HPDML COMPREHENSIVE TESTING PIPELINE")
        print("=" * 80)
        
        # Test the model
        test_metrics = self.test_model_comprehensive('best_model.pth', 'test')
        
        if test_metrics is None:
            return
        
        # Display all metrics
        self.display_comprehensive_metrics(test_metrics)
        
        # Save results
        self.save_test_results(test_metrics, 'final_test_results.json')
        
        print("\n" + "="*80)
        print("✅ COMPREHENSIVE TESTING COMPLETED!")
        print("="*80)
        print("📁 Generated reports:")
        print("   - final_test_results.json")
        print("\n🎯 Ready for analysis!")
        
        return test_metrics

def main():
    tester = HPDMLTester()
    tester.run_comprehensive_test()

if __name__ == "__main__":
    main()