# run_hpdml_simple_final.py
import torch
import os
import numpy as np
from pathlib import Path
import pickle

# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''
torch.set_default_device('cpu')

def run_hpdml():
    """Simple HPDML runner that just works"""
    print("🚀 HPDML TRAINING - SIMPLE VERSION")
    print("=" * 50)
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        # Complete config
        config = {
            'model': {
                'lstm_hidden1': 64, 'lstm_hidden2': 32,
                'gnn_hidden1': 64, 'gnn_hidden2': 32,
                'fusion_output': 32, 'lstm_output': 32, 'gnn_output': 32,
                'q_hidden': 16, 'num_actions': 4, 'dropout': 0.0,
            },
            'training': {
                'learning_rate': 0.001, 'batch_size': 16, 'max_episodes': 3,
                'replay_capacity': 500, 'target_update_frequency': 20,
                'initial_epsilon': 1.0, 'epsilon_min': 0.1, 'epsilon_decay': 0.99,
                'gamma': 0.95, 'validation_frequency': 1, 'patience': 3,
                'save_interval': 2
            }
        }
        
        print("1. Creating trainer...")
        trainer = HPDMLTrainer(config=config)
        print("   ✅ Trainer created")
        
        # Load small data sample
        print("2. Loading data...")
        sequences_dir = Path("/mnt/e/HPDML/zero-day-research/sequences")
        graphs_dir = Path("/mnt/e/HPDML/zero-day-research/graphs")
        
        # Load first chunk
        sequences = np.load(sequences_dir / "training_sequences_chunk_1.npy", allow_pickle=True)
        labels = np.load(sequences_dir / "training_labels_chunk_1_numeric.npy")
        
        with open(graphs_dir / "training_graph_data.pkl", 'rb') as f:
            graph_data = pickle.load(f)
        
        # Process 100 sequences
        def process_seqs(seq_batch):
            processed = []
            for seq in seq_batch:
                numeric_seq = []
                for timestep in seq:
                    numeric_timestep = [float(x) if isinstance(x, (int, float, np.number)) else 0.0 for x in timestep]
                    while len(numeric_timestep) < 52:
                        numeric_timestep.append(0.0)
                    numeric_seq.append(numeric_timestep[:52])
                processed.append(numeric_seq)
            return np.array(processed, dtype=np.float32)
        
        sample_size = 100
        train_seqs = process_seqs(sequences[:sample_size])
        train_labels = labels[:sample_size]
        
        # Prepare graph features
        graph_features = np.zeros((sample_size, 52), dtype=np.float32)
        for i in range(sample_size):
            graph_features[i] = graph_data['node_features'][i % len(graph_data['node_features'])]
        
        # Convert to tensors
        train_seqs_tensor = torch.FloatTensor(train_seqs)
        train_graphs_tensor = torch.FloatTensor(graph_features)
        train_labels_tensor = torch.LongTensor(train_labels)
        
        print(f"   ✅ Data loaded: {train_seqs_tensor.shape}, {train_graphs_tensor.shape}, {train_labels_tensor.shape}")
        
        # Validation data (small subset)
        val_seqs_tensor = train_seqs_tensor[:20]
        val_graphs_tensor = train_graphs_tensor[:20]
        val_labels_tensor = train_labels_tensor[:20]
        
        print("3. Starting training...")
        print("   🎯 Training with 100 sequences, 20 validation")
        print("   📝 Check hpdml_training.log for details")
        
        # Train!
        trainer.train(
            train_sequences=train_seqs_tensor,
            train_graphs=train_graphs_tensor,
            train_labels=train_labels_tensor,
            val_sequences=val_seqs_tensor,
            val_graphs=val_graphs_tensor,
            val_labels=val_labels_tensor
        )
        
        print("✅ TRAINING COMPLETED!")
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_hpdml()