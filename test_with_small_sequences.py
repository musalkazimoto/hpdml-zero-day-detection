# test_with_small_sequences.py
import numpy as np
import pickle
import os
from pathlib import Path

def load_small_sequence_sample():
    """Load a small sample of sequences for testing"""
    print("=== Loading Small Sequence Sample ===")
    
    sequences_dir = Path("/mnt/e/HPDML/zero-day-research/sequences")
    
    # Load just one chunk from training sequences
    training_chunks = list(sequences_dir.glob("training_sequences_chunk_*.npy"))
    
    if not training_chunks:
        print("No training sequence chunks found!")
        return None, None, None
    
    # Load first chunk
    first_chunk = training_chunks[0]
    print(f"Loading: {first_chunk.name}")
    
    sequences = np.load(first_chunk, allow_pickle=True)
    print(f"Loaded sequences: {sequences.shape}")
    
    # Load corresponding labels
    labels_file = first_chunk.parent / f"{first_chunk.stem.replace('sequences', 'labels')}.npy"
    if labels_file.exists():
        labels = np.load(labels_file, allow_pickle=True)
        print(f"Loaded labels: {labels.shape}")
        unique_labels, counts = np.unique(labels, return_counts=True)
        print(f"Label distribution: {dict(zip(unique_labels, counts))}")
    else:
        labels = None
        print("No labels file found")
    
    # Load corresponding rewards
    rewards_file = first_chunk.parent / f"{first_chunk.stem.replace('sequences', 'rewards')}.npy"
    if rewards_file.exists():
        rewards = np.load(rewards_file, allow_pickle=True)
        print(f"Loaded rewards: {rewards.shape}")
        unique_rewards, counts = np.unique(rewards, return_counts=True)
        print(f"Reward distribution: {dict(zip(unique_rewards, counts))}")
    else:
        rewards = None
        print("No rewards file found")
    
    return sequences, labels, rewards

def extract_numeric_features_fixed(sequences_chunk):
    """Extract only numeric features from mixed-type sequences and ensure correct shape (10, 52)"""
    if sequences_chunk is None:
        return None
    
    numeric_sequences = []
    
    for sequence in sequences_chunk:
        numeric_sequence = []
        for timestep in sequence:
            numeric_timestep = []
            
            # Process each feature in the timestep
            for feature in timestep:
                if isinstance(feature, (int, float, np.number)):
                    numeric_timestep.append(float(feature))
                elif isinstance(feature, str):
                    # Try to convert string to float, otherwise use 0
                    try:
                        numeric_timestep.append(float(feature))
                    except (ValueError, TypeError):
                        numeric_timestep.append(0.0)
                else:
                    numeric_timestep.append(0.0)
            
            # If we have fewer than 52 features, pad with zeros
            while len(numeric_timestep) < 52:
                numeric_timestep.append(0.0)
            
            # If we have more than 52 features, truncate (shouldn't happen)
            if len(numeric_timestep) > 52:
                numeric_timestep = numeric_timestep[:52]
                
            numeric_sequence.append(numeric_timestep)
        
        numeric_sequences.append(numeric_sequence)
    
    return np.array(numeric_sequences, dtype=np.float32)

def analyze_sequence_content(sequences_chunk, sample_size=5):
    """Analyze the content of sequences"""
    print(f"\n=== Sequence Content Analysis (first {sample_size} sequences) ===")
    
    for i in range(min(sample_size, len(sequences_chunk))):
        sequence = sequences_chunk[i]
        print(f"\nSequence {i}:")
        print(f"  Shape: {sequence.shape}")
        print(f"  Data types in first timestep: {[type(x).__name__ for x in sequence[0][:10]]}")  # First 10 features
        
        # Count types in first timestep
        string_count = sum(1 for x in sequence[0] if isinstance(x, str))
        float_count = sum(1 for x in sequence[0] if isinstance(x, (float, np.float32, np.float64)))
        int_count = sum(1 for x in sequence[0] if isinstance(x, (int, np.int32, np.int64)))
        bool_count = sum(1 for x in sequence[0] if isinstance(x, (bool, np.bool_)))
        
        print(f"  Type counts in timestep 0 - Strings: {string_count}, Floats: {float_count}, Ints: {int_count}, Bools: {bool_count}")
        
        # Show sample values
        if string_count > 0:
            strings = [x for x in sequence[0] if isinstance(x, str)]
            print(f"  String values: {strings[:3]}")  # First 3 strings
        
        if float_count > 0:
            floats = [x for x in sequence[0] if isinstance(x, (float, np.float32, np.float64))]
            print(f"  Float range: [{min(floats):.3f}, {max(floats):.3f}]")

def test_sequence_processing():
    """Test processing a small batch of sequences"""
    print("\n=== Testing Sequence Processing ===")
    
    sequences, labels, rewards = load_small_sequence_sample()
    
    if sequences is None:
        print("Failed to load sequences")
        return
    
    # Analyze original sequences
    analyze_sequence_content(sequences)
    
    # Take a very small sample for testing
    sample_size = min(100, len(sequences))
    sample_sequences = sequences[:sample_size]
    sample_labels = labels[:sample_size] if labels is not None else None
    sample_rewards = rewards[:sample_size] if rewards is not None else None
    
    print(f"\n=== Processing Sample ===")
    print(f"Sample size: {sample_size}")
    print(f"Sample sequences shape: {sample_sequences.shape}")
    
    # Process the sample
    processed_sequences = extract_numeric_features_fixed(sample_sequences)
    print(f"Processed sequences shape: {processed_sequences.shape}")
    print(f"Processed sequences dtype: {processed_sequences.dtype}")
    print(f"Value range: {processed_sequences.min():.3f} to {processed_sequences.max():.3f}")
    print(f"NaN values: {np.isnan(processed_sequences).sum()}")
    print(f"Inf values: {np.isinf(processed_sequences).sum()}")
    
    # Verify the shape is correct (10, 52)
    if processed_sequences.shape[1:] == (10, 52):
        print("✅ Shape verification: CORRECT (10, 52)")
    else:
        print(f"❌ Shape verification: INCORRECT. Expected (10, 52), got {processed_sequences.shape[1:]}")
    
    # Test if we can create a simple model with this data
    print(f"\n=== Model Compatibility Test ===")
    try:
        import tensorflow as tf
        # Simple test to see if data is compatible with TensorFlow
        test_input = tf.constant(processed_sequences[:1])  # First sequence
        print(f"✅ TensorFlow compatibility: OK")
        print(f"   Input shape for model: {test_input.shape}")
    except ImportError:
        print("⚠️  TensorFlow not available, skipping model compatibility test")
    
    # Test memory usage
    print(f"\n=== Memory Usage ===")
    memory_mb = processed_sequences.nbytes / (1024 * 1024)
    print(f"Processed sequences memory: {memory_mb:.2f} MB")
    
    # Test batch processing
    print(f"\n=== Batch Processing Test ===")
    batch_size = 32
    num_batches = len(processed_sequences) // batch_size
    print(f"Can create {num_batches} batches of size {batch_size}")
    
    if sample_labels is not None:
        print(f"\n=== Label Analysis ===")
        unique_labels, counts = np.unique(sample_labels, return_counts=True)
        print(f"Labels in sample: {dict(zip(unique_labels, counts))}")
        
        # Check if labels match your known classes (0-6)
        known_classes = set(range(7))  # Based on your label_encoded having 7 classes
        sample_classes = set(unique_labels)
        if sample_classes.issubset(known_classes):
            print("✅ Labels compatible with known classes (0-6)")
        else:
            print(f"⚠️  Unexpected labels: {sample_classes - known_classes}")
    
    if sample_rewards is not None:
        print(f"\n=== Reward Analysis ===")
        unique_rewards, counts = np.unique(sample_rewards, return_counts=True)
        print(f"Rewards in sample: {dict(zip(unique_rewards, counts))}")
    
    return processed_sequences, sample_labels, sample_rewards

def test_multiple_chunks():
    """Test loading multiple chunks to verify consistency"""
    print("\n" + "="*60)
    print("TESTING MULTIPLE CHUNKS CONSISTENCY")
    print("="*60)
    
    sequences_dir = Path("/mnt/e/HPDML/zero-day-research/sequences")
    training_chunks = sorted(sequences_dir.glob("training_sequences_chunk_*.npy"))
    
    if len(training_chunks) < 2:
        print("Need at least 2 chunks for consistency test")
        return
    
    # Test first 3 chunks
    for i in range(min(3, len(training_chunks))):
        chunk_file = training_chunks[i]
        print(f"\n--- Testing Chunk {i+1}: {chunk_file.name} ---")
        
        sequences = np.load(chunk_file, allow_pickle=True)
        print(f"  Shape: {sequences.shape}")
        print(f"  Data type: {sequences.dtype}")
        
        # Check first sequence shape
        if len(sequences) > 0:
            first_seq = sequences[0]
            print(f"  First sequence shape: {first_seq.shape}")
            
            # Check data types in first timestep
            first_timestep = first_seq[0]
            string_count = sum(1 for x in first_timestep if isinstance(x, str))
            print(f"  String features in timestep 0: {string_count}")
        
        # Process a small sample
        sample = sequences[:10]
        processed = extract_numeric_features_fixed(sample)
        print(f"  Processed shape: {processed.shape}")
        print(f"  Shape consistent: {processed.shape[1:] == (10, 52)}")

if __name__ == "__main__":
    print("🎯 SEQUENCE LOADING AND PROCESSING TEST")
    print("=" * 70)
    
    # Test single chunk processing
    processed_sequences, labels, rewards = test_sequence_processing()
    
    # Test multiple chunks consistency
    test_multiple_chunks()
    
    print("\n" + "=" * 70)
    print("✅ SEQUENCE TESTING COMPLETED!")
    
    if processed_sequences is not None:
        print(f"\n📊 FINAL SUMMARY:")
        print(f"   • Processed sequences: {processed_sequences.shape}")
        print(f"   • Data type: {processed_sequences.dtype}")
        print(f"   • Value range: [{processed_sequences.min():.3f}, {processed_sequences.max():.3f}]")
        print(f"   • Memory usage: {processed_sequences.nbytes / (1024 * 1024):.2f} MB")
        print(f"   • Model ready: {processed_sequences.shape[1:] == (10, 52)}")
        
        if labels is not None:
            unique_labels = np.unique(labels)
            print(f"   • Labels present: {len(unique_labels)} classes")
        
        if rewards is not None:
            unique_rewards = np.unique(rewards)
            print(f"   • Rewards present: {len(unique_rewards)} types")