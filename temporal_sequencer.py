"""
Temporal Sequencer for HPDML Modeling - Resume Capable Version
Saves progress and can resume from last completed chunk
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Any, Optional, Generator
import warnings
from collections import defaultdict, Counter
import pickle
import gc

warnings.filterwarnings('ignore')

class TemporalSequencer:
    """
    Creates temporal sequences for LSTM branch of HPDML
    Resume-capable version that saves progress
    """
    
    def __init__(self, data_dir: str = "./", sequence_length: int = 10, features_dim: int = 52, chunk_size: int = 5000):  # Reduced chunk size
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.features_dim = features_dim
        self.chunk_size = chunk_size  # Reduced to 5K for better memory
        self.reward_system = {
            'BENIGN': 1.0,      # Normal traffic
            'KNOWN_ATTACK': 1.5, # Training-known attacks  
            'ZERO_DAY': 3.0      # Unseen attacks
        }
        self.metadata = {}
        self.progress_file = self.data_dir / 'sequence_progress.json'
        
    def load_progress(self) -> Dict:
        """Load progress from previous run"""
        if self.progress_file.exists():
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {'training_chunk': 0, 'validation_chunk': 0, 'test_chunk': 0}
    
    def save_progress(self, progress: Dict):
        """Save current progress"""
        with open(self.progress_file, 'w') as f:
            json.dump(progress, f, indent=2)
    
    def safe_load_chunks(self, file_path: Path, start_chunk: int = 0) -> Generator[pd.DataFrame, None, None]:
        """Load data in chunks with error handling and resume capability"""
        print(f"   Loading {file_path} in chunks from chunk {start_chunk}...")
        try:
            chunk_count = 0
            for chunk in pd.read_csv(file_path, chunksize=self.chunk_size, low_memory=False):
                if chunk_count < start_chunk:
                    chunk_count += 1
                    continue  # Skip chunks we've already processed
                    
                chunk_count += 1
                print(f"     Loaded chunk {chunk_count}")
                yield chunk, chunk_count
        except Exception as e:
            print(f"   ⚠️  Error loading chunks: {e}")
            return
    
    def assign_rewards_chunk(self, chunk: pd.DataFrame, dataset_type: str) -> np.ndarray:
        """Assign rewards for a chunk with error handling"""
        try:
            rewards = []
            zero_day_classes = ['Web_Attack_Brute_Force', 'Web_Attack_XSS', 
                              'Web_Attack_SQL_Injection', 'Infiltration']
            
            for label in chunk['Label']:
                if label == 'BENIGN':
                    rewards.append(self.reward_system['BENIGN'])
                elif label in zero_day_classes:
                    if dataset_type == 'test':
                        rewards.append(self.reward_system['ZERO_DAY'])
                    else:
                        rewards.append(self.reward_system['KNOWN_ATTACK'])
                else:
                    rewards.append(self.reward_system['KNOWN_ATTACK'])
            
            return np.array(rewards)
        except Exception as e:
            print(f"   ⚠️  Error assigning rewards: {e}")
            return np.ones(len(chunk)) * self.reward_system['KNOWN_ATTACK']
    
    def create_sequences_simple(self, chunk: pd.DataFrame, rewards_chunk: np.ndarray) -> Tuple[List, List, List]:
        """Create sequences from a single chunk with error handling"""
        try:
            feature_cols = [col for col in chunk.columns if col != 'Label']
            if len(feature_cols) > self.features_dim:
                feature_cols = feature_cols[:self.features_dim]
            
            features = chunk[feature_cols].values
            labels = chunk['Label'].values
            
            sequences = []
            sequence_labels = []
            sequence_rewards = []
            
            for i in range(len(features) - self.sequence_length + 1):
                sequence = features[i:i + self.sequence_length]
                
                if len(sequence) == self.sequence_length:
                    sequences.append(sequence)
                    sequence_labels.append(labels[i + self.sequence_length - 1])
                    sequence_rewards.append(rewards_chunk[i + self.sequence_length - 1])
            
            return sequences, sequence_labels, sequence_rewards
            
        except Exception as e:
            print(f"   ⚠️  Error creating sequences: {e}")
            return [], [], []
    
    def save_sequences_incrementally(self, sequences: List, labels: List, rewards: List, dataset_type: str, chunk_count: int):
        """Save sequences incrementally to avoid memory buildup"""
        output_dir = self.data_dir / 'sequences'
        output_dir.mkdir(exist_ok=True)
        
        # Convert to numpy and save this chunk
        if sequences:
            sequences_array = np.array(sequences)
            labels_array = np.array(labels)
            rewards_array = np.array(rewards)
            
            # Save this chunk
            np.save(output_dir / f'{dataset_type}_sequences_chunk_{chunk_count}.npy', sequences_array)
            np.save(output_dir / f'{dataset_type}_labels_chunk_{chunk_count}.npy', labels_array)
            np.save(output_dir / f'{dataset_type}_rewards_chunk_{chunk_count}.npy', rewards_array)
            
            print(f"     ✓ Saved chunk {chunk_count} ({len(sequences_array):,} sequences)")
            
            # Update metadata
            self.metadata[f'{dataset_type}_chunk_{chunk_count}'] = len(sequences_array)
            
            # Clean up
            del sequences_array, labels_array, rewards_array
            gc.collect()
    
    def process_dataset_resumable(self, file_path: Path, dataset_type: str, progress: Dict) -> int:
        """Process dataset with resume capability and incremental saving"""
        print(f"   Processing {dataset_type} set (RESUMABLE MODE)...")
        
        start_chunk = progress.get(f'{dataset_type}_chunk', 0)
        print(f"     Starting from chunk {start_chunk}")
        
        chunk_count = start_chunk
        total_sequences = 0
        
        try:
            for chunk, current_chunk in self.safe_load_chunks(file_path, start_chunk):
                if chunk is None:
                    break
                    
                chunk_count = current_chunk
                
                try:
                    # Assign rewards
                    rewards_chunk = self.assign_rewards_chunk(chunk, dataset_type)
                    
                    # Create sequences
                    sequences_chunk, labels_chunk, rewards_seq_chunk = self.create_sequences_simple(
                        chunk, rewards_chunk
                    )
                    
                    if sequences_chunk:
                        # Save this chunk immediately
                        self.save_sequences_incrementally(
                            sequences_chunk, labels_chunk, rewards_seq_chunk, 
                            dataset_type, chunk_count
                        )
                        total_sequences += len(sequences_chunk)
                    
                    print(f"     Chunk {chunk_count}: {len(sequences_chunk):,} sequences (Total: {total_sequences:,})")
                    
                    # Save progress after each chunk
                    progress[f'{dataset_type}_chunk'] = chunk_count
                    self.save_progress(progress)
                    
                    # Clean up memory aggressively
                    del sequences_chunk, labels_chunk, rewards_seq_chunk, chunk, rewards_chunk
                    gc.collect()
                    
                    # Process fewer chunks at a time to avoid memory buildup
                    if chunk_count % 50 == 0:  # Save and could stop here
                        print(f"     Checkpoint at chunk {chunk_count} - safe to interrupt")
                        
                except Exception as e:
                    print(f"     ⚠️  Error processing chunk {chunk_count}: {e}")
                    continue
            
        except Exception as e:
            print(f"   ⚠️  Major error in dataset processing: {e}")
        
        print(f"     Final: {total_sequences:,} sequences from {chunk_count} chunks")
        self.metadata[f'{dataset_type}_total_sequences'] = total_sequences
        self.metadata[f'{dataset_type}_total_chunks'] = chunk_count
        
        return total_sequences
    
    def combine_chunked_sequences(self, dataset_type: str):
        """Combine all chunked sequences into single files"""
        print(f"   Combining {dataset_type} sequences...")
        
        output_dir = self.data_dir / 'sequences'
        all_sequences = []
        all_labels = []
        all_rewards = []
        
        chunk_count = 0
        while True:
            seq_file = output_dir / f'{dataset_type}_sequences_chunk_{chunk_count}.npy'
            if not seq_file.exists():
                break
                
            try:
                sequences = np.load(seq_file)
                labels = np.load(output_dir / f'{dataset_type}_labels_chunk_{chunk_count}.npy')
                rewards = np.load(output_dir / f'{dataset_type}_rewards_chunk_{chunk_count}.npy')
                
                all_sequences.append(sequences)
                all_labels.append(labels)
                all_rewards.append(rewards)
                
                chunk_count += 1
            except:
                break
        
        if all_sequences:
            combined_sequences = np.vstack(all_sequences)
            combined_labels = np.concatenate(all_labels)
            combined_rewards = np.concatenate(all_rewards)
            
            # Save combined
            np.save(output_dir / f'{dataset_type}_sequences.npy', combined_sequences)
            np.save(output_dir / f'{dataset_type}_labels.npy', combined_labels)
            np.save(output_dir / f'{dataset_type}_rewards.npy', combined_rewards)
            
            print(f"     ✓ Combined {chunk_count} chunks into {len(combined_sequences):,} sequences")
            
            # Clean up chunk files
            for i in range(chunk_count):
                try:
                    (output_dir / f'{dataset_type}_sequences_chunk_{i}.npy').unlink()
                    (output_dir / f'{dataset_type}_labels_chunk_{i}.npy').unlink()
                    (output_dir / f'{dataset_type}_rewards_chunk_{i}.npy').unlink()
                except:
                    pass
    
    def prepare_sequences_resumable(self) -> Dict[str, Any]:
        """
        Resume-capable sequence preparation
        """
        print("IMPLEMENTING TEMPORAL SEQUENCE PREPARATION")
        print("Section 3.3.3.6: Sequences Preparation for HPDML Modelling")
        print("RESUME-CAPABLE VERSION - CAN CONTINUE AFTER INTERRUPTION")
        print("="*70)
        
        # Load progress
        progress = self.load_progress()
        print(f"Loaded progress: Training chunk {progress.get('training_chunk', 0)}")
        
        try:
            # Define file paths
            train_path = self.data_dir / 'EMERGENCY_train_balanced.csv'
            if not train_path.exists():
                train_path = self.data_dir / 'train_balanced.csv'
            
            val_path = self.data_dir / 'validation_dataset.csv'
            test_path = self.data_dir / 'test_dataset.csv'
            
            # Verify files exist
            for path in [train_path, val_path, test_path]:
                if not path.exists():
                    print(f"   ⚠️  File not found: {path}")
                    return self.metadata
            
            print("1. Processing datasets with resume capability...")
            
            # Training sequences
            if progress.get('training_complete', False):
                print("\n   TRAINING DATA ALREADY COMPLETED")
            else:
                print("\n   PROCESSING TRAINING DATA...")
                train_sequences = self.process_dataset_resumable(train_path, 'training', progress)
                if train_sequences > 0:
                    progress['training_complete'] = True
                    self.save_progress(progress)
            
            # Validation sequences
            if progress.get('validation_complete', False):
                print("\n   VALIDATION DATA ALREADY COMPLETED")
            else:
                print("\n   PROCESSING VALIDATION DATA...")
                val_sequences = self.process_dataset_resumable(val_path, 'validation', progress)
                if val_sequences > 0:
                    progress['validation_complete'] = True
                    self.save_progress(progress)
            
            # Test sequences
            if progress.get('test_complete', False):
                print("\n   TEST DATA ALREADY COMPLETED")
            else:
                print("\n   PROCESSING TEST DATA...")
                test_sequences = self.process_dataset_resumable(test_path, 'test', progress)
                if test_sequences > 0:
                    progress['test_complete'] = True
                    self.save_progress(progress)
            
            # Combine all chunks
            print("\n5. Combining chunked sequences...")
            self.combine_chunked_sequences('training')
            self.combine_chunked_sequences('validation')
            self.combine_chunked_sequences('test')
            
            print("\n" + "="*70)
            print("🎯 TEMPORAL SEQUENCE PREPARATION COMPLETED!")
            print("="*70)
            
            return self.metadata
            
        except Exception as e:
            print(f"❌ Error in sequence preparation: {e}")
            print("Progress saved - can resume later")
            return self.metadata


def main():
    """Main execution function"""
    try:
        # Initialize with smaller chunk size
        sequencer = TemporalSequencer(
            data_dir="./", 
            sequence_length=10, 
            features_dim=52,
            chunk_size=5000  # Reduced to 5K for better memory
        )
        
        # Prepare sequences with resume capability
        metadata = sequencer.prepare_sequences_resumable()
        
        print("✓ Temporal sequences ready for HPDML LSTM branch!")
        return metadata
        
    except Exception as e:
        print(f"❌ Sequence preparation failed: {e}")
        return None


if __name__ == "__main__":
    metadata = main()