"""
HPDML Validation Pipeline - FIXED VERSION
Uses correct sequences and proper data loading
"""

import torch
import numpy as np
import logging
from pathlib import Path
import pickle
import gc
from Training import HybridHPDML
import time
import json

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class HPDMLValidator:
    def __init__(self, data_dir: str = "/mnt/e/HPDML/zero-day-research/"):
        self.data_dir = Path(data_dir)
        self.setup_logging()
    
    def setup_logging(self):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def safe_numpy_load(self, file_path: Path):
        """Load numpy file with memory mapping"""
        try:
            return np.load(file_path, allow_pickle=True, mmap_mode='r')
        except Exception as e:
            self.logger.error(f"Failed to load {file_path}: {e}")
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
            self.logger.error(f"Error converting sequences: {e}")
            return None
    
    def convert_categories_to_numeric(self, categories_chunk):
        """Convert category strings to numeric labels - 3 CLASSES for validation"""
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
            self.logger.info(f"✅ Loaded {dataset_type} graph: {node_features.shape[0]} nodes, {node_features.shape[1]} features")
            return node_features
        except Exception as e:
            self.logger.error(f"Failed to load {dataset_type} graph: {e}")
            return torch.randn(200, 52).to(device)
    
    def get_sequence_files(self, dataset_type: str):
        """FIXED: Get sequences from correct directory"""
        sequences_dir = self.data_dir / 'table3_compliant_sequences_52'
        
        if not sequences_dir.exists():
            self.logger.error(f"Sequences directory not found: {sequences_dir}")
            sequences_dir = self.data_dir / 'sequences'
        
        sequence_file = sequences_dir / f'{dataset_type}_sequences.npy'
        categories_file = sequences_dir / f'{dataset_type}_categories.npy'
        
        if sequence_file.exists() and categories_file.exists():
            self.logger.info(f"✅ Found sequences for {dataset_type}")
            return [(sequence_file, categories_file)]
        else:
            self.logger.error(f"❌ Sequence files not found for {dataset_type}")
            return []
    
    def validate_model(self, model, dataset_type: str = 'validation'):
        """Validate model and return detailed accuracy metrics"""
        model.eval()
        correct_predictions = 0
        total_samples = 0
        
        # Track per-class performance
        class_correct = [0, 0, 0]  # Normal, Known Attack, Zero-Day
        class_total = [0, 0, 0]
        
        graph_nodes = self.load_graph_data(dataset_type)
        sequence_files = self.get_sequence_files(dataset_type)
        
        self.logger.info(f"🔍 Validating on {dataset_type} dataset...")
        
        start_time = time.time()
        
        with torch.no_grad():
            for sequence_file, categories_file in sequence_files:
                self.logger.info(f"  Processing {sequence_file.name}")
                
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
                self.logger.info(f"    Samples: {len(numeric_labels):,}, "
                               f"Normal: {label_dist.get(0, 0):,}, "
                               f"Known Attack: {label_dist.get(1, 0):,}, "
                               f"Zero-Day: {label_dist.get(2, 0):,}")
                
                # Process in batches to avoid memory issues
                batch_size = 32
                for start_idx in range(0, len(numeric_sequences), batch_size):
                    end_idx = min(start_idx + batch_size, len(numeric_sequences))
                    
                    sequences_batch = numeric_sequences[start_idx:end_idx]
                    labels_batch = numeric_labels[start_idx:end_idx]
                    
                    sequences_tensor = torch.tensor(sequences_batch, dtype=torch.float32).to(device)
                    
                    # Forward pass - handle 2-class output from training model
                    q_values, classification_logits = model(
                        sequences_tensor, 
                        graph_nodes.unsqueeze(0).repeat(len(sequences_batch), 1, 1)
                    )
                    
                    # Convert 2-class output to 3-class for validation
                    # Training model outputs 2 classes, but validation has 3 classes
                    # Zero-Day will be misclassified, that's expected
                    predictions = torch.argmax(classification_logits, dim=1).cpu().numpy()
                    
                    # Update overall accuracy
                    batch_correct = (predictions == labels_batch).sum()
                    correct_predictions += batch_correct
                    total_samples += len(labels_batch)
                    
                    # Update per-class accuracy
                    for true_label, pred_label in zip(labels_batch, predictions):
                        class_total[true_label] += 1
                        if true_label == pred_label:
                            class_correct[true_label] += 1
                    
                    del sequences_tensor
                    gc.collect()
                
                del sequences, numeric_sequences, categories, numeric_labels
                gc.collect()
        
        validation_time = time.time() - start_time
        
        # Calculate metrics
        overall_accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
        
        # Per-class accuracy
        class_accuracy = []
        for i in range(3):
            if class_total[i] > 0:
                class_accuracy.append(class_correct[i] / class_total[i])
            else:
                class_accuracy.append(0.0)
        
        model.train()
        
        return {
            'overall_accuracy': overall_accuracy,
            'class_accuracy': {
                'normal': class_accuracy[0],
                'known_attack': class_accuracy[1],
                'zero_day': class_accuracy[2]
            },
            'class_samples': {
                'normal': class_total[0],
                'known_attack': class_total[1], 
                'zero_day': class_total[2]
            },
            'total_samples': total_samples,
            'validation_time': validation_time
        }
    
    def validate_during_training(self, model_path: str = 'final_model.pth'):
        """Validate a trained model with detailed reporting"""
        if not Path(model_path).exists():
            self.logger.error(f"❌ Model file {model_path} not found")
            return None
        
        self.logger.info(f"🧪 Loading model: {model_path}")
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device)
        model = HybridHPDML()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        # Validate on validation set
        self.logger.info("📊 Starting validation on VALIDATION set...")
        validation_metrics = self.validate_model(model, 'validation')
        
        # Validate on test set (optional)
        self.logger.info("🧪 Starting validation on TEST set...")
        test_metrics = self.validate_model(model, 'test')
        
        # Display results
        self.logger.info("\n" + "="*70)
        self.logger.info("🎯 VALIDATION RESULTS - VALIDATION SET")
        self.logger.info("="*70)
        self._display_metrics(validation_metrics)
        
        self.logger.info("\n" + "="*70)
        self.logger.info("🧪 TEST RESULTS - TEST SET")
        self.logger.info("="*70)
        self._display_metrics(test_metrics)
        
        # Save results to file
        self._save_validation_results(model_path, validation_metrics, test_metrics)
        
        return {
            'validation': validation_metrics,
            'test': test_metrics
        }
    
    def _display_metrics(self, metrics):
        """Display metrics in formatted way"""
        self.logger.info(f"📈 Overall Accuracy: {metrics['overall_accuracy']:.3f}")
        self.logger.info(f"⏱️  Validation Time: {metrics['validation_time']:.2f}s")
        self.logger.info(f"📊 Total Samples: {metrics['total_samples']:,}")
        
        self.logger.info("\n🔍 Per-Class Performance:")
        self.logger.info(f"   Normal:       {metrics['class_accuracy']['normal']:.3f} "
                        f"({metrics['class_samples']['normal']:,} samples)")
        self.logger.info(f"   Known Attack: {metrics['class_accuracy']['known_attack']:.3f} "
                        f"({metrics['class_samples']['known_attack']:,} samples)")
        self.logger.info(f"   Zero-Day:     {metrics['class_accuracy']['zero_day']:.3f} "
                        f"({metrics['class_samples']['zero_day']:,} samples)")
        
        # Performance interpretation
        accuracy = metrics['overall_accuracy']
        if accuracy >= 0.90:
            performance = "🎉 EXCELLENT"
        elif accuracy >= 0.85:
            performance = "✅ VERY GOOD" 
        elif accuracy >= 0.80:
            performance = "👍 GOOD"
        elif accuracy >= 0.75:
            performance = "⚠️  ACCEPTABLE"
        else:
            performance = "❌ NEEDS IMPROVEMENT"
            
        self.logger.info(f"\n📋 Performance Assessment: {performance}")
    
    def _save_validation_results(self, model_path, validation_metrics, test_metrics):
        """Save validation results to JSON file"""
        results = {
            'model_path': model_path,
            'validation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'validation_set': validation_metrics,
            'test_set': test_metrics
        }
        
        output_file = f"validation_results_{Path(model_path).stem}.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"💾 Results saved to: {output_file}")

def main():
    print("🎯 HPDML Validation Pipeline - FIXED VERSION")
    print("Uses correct sequences and proper data loading")
    print("=" * 70)
    
    try:
        validator = HPDMLValidator()
        
        # Try to validate the best model first
        model_paths = ['best_model.pth', 'final_model.pth', 'model_episode_0.pth']
        
        for model_path in model_paths:
            if Path(model_path).exists():
                print(f"\n🔍 Found model: {model_path}")
                results = validator.validate_during_training(model_path)
                if results:
                    print(f"✅ Validation completed for {model_path}!")
                    print(f"   Validation Accuracy: {results['validation']['overall_accuracy']:.3f}")
                    print(f"   Test Accuracy: {results['test']['overall_accuracy']:.3f}")
                break
        else:
            print("❌ No trained model found. Please train a model first.")
            print("💡 Run: python3 Training.py")
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()