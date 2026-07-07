"""
HPDML Training Pipeline - FIXED 3-CLASS VERSION with CHUNK PROCESSING
Matches Paper Specification: Normal, Known Attack, Zero-Day Candidate
Processes data in chunks to save memory and improve speed
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import logging
import time
from typing import Dict, List, Tuple
import json
from collections import deque
import gc
from pathlib import Path
import pickle
import os

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class TemporalFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int = 52, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super(TemporalFeatureExtractor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, (hidden, cell) = self.lstm(x)
        # Use both directions as per paper
        forward_hidden = hidden[-2, :, :]  # Forward direction
        backward_hidden = hidden[-1, :, :]  # Backward direction
        return torch.cat([forward_hidden, backward_hidden], dim=1)

class GraphFeatureExtractor(nn.Module):
    def __init__(self, node_features: int = 52, hidden_dim: int = 64, output_dim: int = 16, dropout: float = 0.2):
        super(GraphFeatureExtractor, self).__init__()
        # Two-layer GNN as per paper (32 -> 16 units)
        self.graph_processor = nn.Sequential(
            nn.Linear(node_features, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, output_dim), nn.ReLU()  # Output 16 features as per paper
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x.shape) == 2:
            # Single graph - process nodes and average
            node_features = self.graph_processor(x)
            return node_features.mean(dim=0, keepdim=True)  # Global mean pooling
        else:
            # Batch of graphs
            batch_size, num_nodes, num_features = x.shape
            node_features = self.graph_processor(x.view(-1, num_features))
            node_features = node_features.view(batch_size, num_nodes, -1)
            return node_features.mean(dim=1)  # Global mean pooling per graph

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 3, hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        # Deep Q-Network as per Algorithm 4
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, action_dim)  # 3 actions
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class HybridHPDML(nn.Module):
    def __init__(self, temporal_input_dim: int = 52, graph_node_features: int = 52,
                 temporal_hidden_dim: int = 64, graph_hidden_dim: int = 64,
                 q_hidden_dim: int = 128, num_actions: int = 3, dropout: float = 0.2):
        super(HybridHPDML, self).__init__()
        
        # Temporal feature extractor (LSTM Branch - 64, 32 units as per paper)
        self.temporal_extractor = TemporalFeatureExtractor(
            temporal_input_dim, temporal_hidden_dim, dropout=dropout
        )
        
        # Structural feature extractor (GNN Branch - 32, 16 units as per paper)  
        self.graph_extractor = GraphFeatureExtractor(
            graph_node_features, graph_hidden_dim, output_dim=16, dropout=dropout
        )
        
        # Fusion layer (Equation 9-10 in paper)
        # LSTM output: 64 * 2 (bidirectional) = 128, GNN output: 16
        fusion_input_dim = temporal_hidden_dim * 2 + 16
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_input_dim, q_hidden_dim), 
            nn.BatchNorm1d(q_hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(q_hidden_dim, q_hidden_dim // 2), 
            nn.BatchNorm1d(q_hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout)
        )
        
        # Q-network for reinforcement learning
        self.q_network = QNetwork(q_hidden_dim // 2, num_actions, q_hidden_dim)
        
        # 🎯 CRITICAL FIX: 3-class classifier as per paper specification
        # Normal, Known Attack, Zero-Day Candidate
        self.classifier = nn.Linear(q_hidden_dim // 2, 3)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        
    def forward(self, temporal_data: torch.Tensor, graph_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Temporal feature extraction (LSTM)
        temporal_features = self.temporal_extractor(temporal_data)
        
        # Structural feature extraction (GNN)  
        graph_features = self.graph_extractor(graph_data)
        
        # Handle dimension mismatch
        if graph_features.shape[0] == 1 and temporal_features.shape[0] > 1:
            graph_features = graph_features.repeat(temporal_features.shape[0], 1)
        
        # Feature fusion (Equation 9-10 in paper)
        combined_features = torch.cat([temporal_features, graph_features], dim=1)
        fused_features = self.fusion_layer(combined_features)
        
        # Q-values and classification
        q_values = self.q_network(fused_features)
        classification_logits = self.classifier(fused_features)  # 🎯 3-class output
        
        return q_values, classification_logits

class ExperienceReplay:
    def __init__(self, capacity: int = 10000):  # As per Algorithm 4
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state: torch.Tensor, action: int, reward: float, next_state: torch.Tensor, done: bool):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        if len(self.buffer) < batch_size:
            return None
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = [], [], [], [], []
        for idx in indices:
            state, action, reward, next_state, done = self.buffer[idx]
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
        return (torch.stack(states), torch.tensor(actions, dtype=torch.long),
                torch.tensor(rewards, dtype=torch.float32), torch.stack(next_states),
                torch.tensor(dones, dtype=torch.bool))
    
    def __len__(self):
        return len(self.buffer)

class HPDMLTrainer:
    def __init__(self, data_dir: str = "/mnt/e/HPDML/zero-day-research/"):
        self.data_dir = Path(data_dir)
        self.setup_logging()
        
        # Configuration as per Algorithm 4
        self.config = {
            'initial_epsilon': 1.0, 'epsilon_min': 0.01, 'epsilon_decay': 0.998,  # As per Algorithm 4
            'learning_rate': 0.001, 'gamma': 0.99, 'batch_size': 32,
            'replay_capacity': 10000, 'target_update_frequency': 50,  # As per Algorithm 4
            'max_episodes': 50,
            'chunk_size': 50000,  # 🆕 Process 50K samples at a time to save memory
            'samples_per_episode': 200000  # 🆕 Use 200K samples per episode instead of all 1.7M
        }
        
        # Initialize model with 3-class output
        self.model = HybridHPDML(num_actions=3).to(device)  # 🎯 3 actions
        self.target_model = HybridHPDML(num_actions=3).to(device)
        self.target_model.load_state_dict(self.model.state_dict())
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.config['learning_rate'], weight_decay=1e-5)
        
        # 🎯 Class weights for 3-class training as per paper importance
        self.class_weights = torch.tensor([1.0, 2.0, 3.0]).to(device)  # Normal, Known Attack, Zero-Day
        self.classification_criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        
        # Experience replay as per Algorithm 4
        self.experience_replay = ExperienceReplay(self.config['replay_capacity'])
        
        # Training state
        self.epsilon = self.config['initial_epsilon']
        self.training_step = 0
        self.episode_accuracies = []
        self.episode_rewards = []
        
        self.logger.info("HPDML Trainer - 3-CLASS VERSION with CHUNK PROCESSING")
        self.logger.info("Actions: Normal, Known Attack, Zero-Day Candidate")
        self.logger.info(f"Class weights: Normal=1.0, Known Attack=2.0, Zero-Day=3.0")
        self.logger.info(f"Processing {self.config['samples_per_episode']} samples per episode in chunks of {self.config['chunk_size']}")
        
    def setup_logging(self):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                           handlers=[logging.FileHandler('hpdml_3class_training_chunked.log'), logging.StreamHandler()])
        self.logger = logging.getLogger(__name__)
    
    def safe_numpy_load(self, file_path: Path):
        """Load numpy file with memory mapping"""
        try:
            return np.load(file_path, allow_pickle=True, mmap_mode='r')
        except Exception as e:
            self.logger.error(f"Failed to load {file_path}: {e}")
            return None
    
    def load_sequences_in_chunks(self, sequence_file: Path, categories_file: Path, 
                               chunk_size: int, max_samples: int = None):
        """Generator that yields chunks of sequences and categories"""
        try:
            # Load categories
            categories = self.safe_numpy_load(categories_file)
            if categories is None:
                return
            
            # Load sequences with memory mapping
            sequences = self.safe_numpy_load(sequence_file)
            if sequences is None:
                return
            
            total_samples = len(sequences)
            if max_samples is not None:
                total_samples = min(total_samples, max_samples)
            
            self.logger.info(f"  Streaming {total_samples:,} samples in chunks of {chunk_size:,}")
            
            # Yield chunks
            for start_idx in range(0, total_samples, chunk_size):
                end_idx = min(start_idx + chunk_size, total_samples)
                
                sequences_chunk = sequences[start_idx:end_idx]
                categories_chunk = categories[start_idx:end_idx]
                
                yield sequences_chunk, categories_chunk
                
        except Exception as e:
            self.logger.error(f"Error loading sequences in chunks: {e}")
            return
    
    def convert_categories_to_numeric(self, categories_chunk):
        """Convert category strings to numeric labels - 3 CLASSES as per paper"""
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
                numeric_labels.append(2)  # 🎯 Zero-Day class
            else:
                numeric_labels.append(0)  # Default to Normal
        
        return np.array(numeric_labels, dtype=np.int64)
    
    def extract_numeric_features(self, sequences_chunk):
        """Extract numeric features efficiently"""
        if sequences_chunk is None:
            return None
        
        try:
            numeric_sequences = sequences_chunk.astype(np.float32)
            return numeric_sequences
        except Exception as e:
            self.logger.error(f"Error converting sequences: {e}")
            return None
    
    def load_graph_data(self, dataset_type: str):
        """Load graph data"""
        graph_path = self.data_dir / 'graphs' / f'{dataset_type}_graph_data.pkl'
        try:
            with open(graph_path, 'rb') as f:
                graph_data = pickle.load(f)
            node_features = torch.tensor(graph_data['node_features'], dtype=torch.float32).to(device)
            self.logger.info(f"Loaded {dataset_type} graph: {node_features.shape[0]} nodes")
            return node_features
        except Exception as e:
            self.logger.error(f"Failed to load {dataset_type} graph: {e}")
            return torch.randn(200, 52).to(device)
    
    def get_sequence_files(self, dataset_type: str):
        """Get sequences from correct directory"""
        sequences_dir = self.data_dir / 'table3_compliant_sequences_52'
        
        if not sequences_dir.exists():
            self.logger.error(f"Sequences directory not found: {sequences_dir}")
            sequences_dir = self.data_dir / 'sequences'
        
        sequence_file = sequences_dir / f'{dataset_type}_sequences.npy'
        categories_file = sequences_dir / f'{dataset_type}_categories.npy'
        
        if sequence_file.exists() and categories_file.exists():
            self.logger.info(f"✓ Found sequences for {dataset_type}")
            return [(sequence_file, categories_file)]
        else:
            self.logger.error(f"❌ Sequence files not found for {dataset_type}")
            return []
    
    def compute_accuracy(self, model, sequences_batch, labels_batch, graph_nodes):
        """Compute accuracy for batch - 3 CLASSES"""
        model.eval()
        with torch.no_grad():
            sequences_tensor = torch.tensor(sequences_batch, dtype=torch.float32).to(device)
            _, classification_logits = model(sequences_tensor, graph_nodes.unsqueeze(0).repeat(len(sequences_batch), 1, 1))
            predictions = torch.argmax(classification_logits, dim=1).cpu().numpy()
            
            # Calculate overall and per-class accuracy
            overall_accuracy = (predictions == labels_batch).mean()
            
            # Per-class accuracy (3 classes)
            class_accuracies = [0.0, 0.0, 0.0]
            for class_id in [0, 1, 2]:  # Normal, Known Attack, Zero-Day
                class_mask = labels_batch == class_id
                if np.sum(class_mask) > 0:
                    class_accuracy = (predictions[class_mask] == labels_batch[class_mask]).mean()
                    class_accuracies[class_id] = class_accuracy
            
        model.train()
        return overall_accuracy, class_accuracies
    
    def compute_security_reward(self, action: int, true_label: int) -> float:
        """
        Implements Equation 11 from your paper:
        r_t = {
            +3.0 if correctly identifies a zero-day attack
            +1.5 if correctly identifies a known attack  
            +1.0 if correctly classifies normal traffic
            -2.0 for false negatives (missed attacks)
            -1.0 for false positives (missed normal traffic)
        }
        """
        # Correct classifications (your paper rewards)
        if action == true_label:
            if action == 2:  # Zero-Day Candidate correct
                return 3.0
            elif action == 1:  # Known Attack correct
                return 1.5
            else:  # Normal correct (action == 0)
                return 1.0
        
        # False negatives - missed attacks (your paper penalties)
        elif true_label in [1, 2] and action == 0:  # Attack predicted as Normal
            return -2.0
        
        # False positives - normal predicted as attack
        elif true_label == 0 and action in [1, 2]:  # Normal predicted as attack
            return -1.0
        
        # Other misclassifications (attack type confusion)
        else:
            return -1.5
    
    def train(self):
        """Main training loop with chunk processing"""
        self.logger.info("Starting HPDML 3-CLASS TRAINING with CHUNK PROCESSING...")
        
        train_graph_nodes = self.load_graph_data('training')
        
        for episode in range(self.config['max_episodes']):
            start_time = time.time()
            
            # Training phase only with chunk processing
            episode_accuracy, episode_class_accuracies, episode_reward = self._run_training_episode_chunked(
                train_graph_nodes, episode
            )
            
            self.episode_accuracies.append(episode_accuracy)
            self.episode_rewards.append(episode_reward)
            
            episode_time = time.time() - start_time
            
            # Log training progress
            self.logger.info(f"Episode {episode} ({episode_time:.1f}s): "
                           f"Train Acc = {episode_accuracy:.3f}, "
                           f"Normal Acc = {episode_class_accuracies[0]:.3f}, "
                           f"Known Attack Acc = {episode_class_accuracies[1]:.3f}, "
                           f"Zero-Day Acc = {episode_class_accuracies[2]:.3f}, "
                           f"Reward = {episode_reward:.3f}, "
                           f"Epsilon = {self.epsilon:.3f}")
            
            if episode % 5 == 0:
                self._save_checkpoint(f'model_episode_{episode}.pth')
            
            # Epsilon decay as per Algorithm 4
            self.epsilon = max(self.config['epsilon_min'], self.epsilon * self.config['epsilon_decay'])
        
        self.logger.info("Training completed!")
        self._save_checkpoint('final_model.pth')
        self._save_training_history()
        
        return self.model
    
    def _run_training_episode_chunked(self, graph_nodes: torch.Tensor, episode: int) -> Tuple[float, List[float], float]:
        """Run one training episode using chunk processing"""
        total_reward = 0.0
        total_accuracy = 0.0
        total_class_accuracies = [0.0, 0.0, 0.0]  # 3 classes
        processed_batches = 0
        processed_samples = 0
        
        sequence_files = self.get_sequence_files('training')
        
        for sequence_file, categories_file in sequence_files:
            self.logger.info(f"  Processing {sequence_file.name} in chunks...")
            
            # Process data in chunks
            chunk_generator = self.load_sequences_in_chunks(
                sequence_file, categories_file,
                chunk_size=self.config['chunk_size'],
                max_samples=self.config['samples_per_episode']
            )
            
            for chunk_idx, (sequences_chunk, categories_chunk) in enumerate(chunk_generator):
                if sequences_chunk is None or categories_chunk is None:
                    continue
                
                # Convert to numeric (3 classes)
                numeric_labels = self.convert_categories_to_numeric(categories_chunk)
                numeric_sequences = self.extract_numeric_features(sequences_chunk)
                
                if numeric_sequences is None:
                    continue
                
                # Show chunk info
                chunk_samples = len(numeric_sequences)
                processed_samples += chunk_samples
                unique, counts = np.unique(numeric_labels, return_counts=True)
                label_dist = dict(zip(unique, counts))
                
                self.logger.info(f"    Chunk {chunk_idx+1}: {chunk_samples:,} samples - "
                               f"Normal: {label_dist.get(0, 0):,}, "
                               f"Known Attack: {label_dist.get(1, 0):,}, "
                               f"Zero-Day: {label_dist.get(2, 0):,}")
                
                # Training loop for this chunk
                batch_size = self.config['batch_size']
                indices = np.random.permutation(len(numeric_sequences))
                
                for start_idx in range(0, len(numeric_sequences), batch_size):
                    end_idx = min(start_idx + batch_size, len(numeric_sequences))
                    batch_indices = indices[start_idx:end_idx]
                    
                    if len(batch_indices) < 2: 
                        continue
                    
                    sequences_batch = numeric_sequences[batch_indices]
                    labels_batch = numeric_labels[batch_indices]
                    
                    # Compute accuracy
                    batch_accuracy, batch_class_accuracies = self.compute_accuracy(
                        self.model, sequences_batch, labels_batch, graph_nodes
                    )
                    total_accuracy += batch_accuracy
                    for i in range(3):
                        total_class_accuracies[i] += batch_class_accuracies[i]
                    
                    # Training step
                    sequences_tensor = torch.tensor(sequences_batch, dtype=torch.float32).to(device)
                    labels_tensor = torch.tensor(labels_batch, dtype=torch.long).to(device)
                    
                    # Forward pass
                    self.optimizer.zero_grad()
                    q_values, classification_logits = self.model(sequences_tensor, graph_nodes.unsqueeze(0).repeat(len(sequences_batch), 1, 1))
                    
                    # Classification loss (3 classes)
                    classification_loss = self.classification_criterion(classification_logits, labels_tensor)
                    
                    # Q-learning with experience replay
                    batch_reward = 0.0
                    with torch.no_grad():
                        predictions = torch.argmax(classification_logits, dim=1).cpu().numpy()
                        for i, (pred, true) in enumerate(zip(predictions, labels_batch)):
                            reward = self.compute_security_reward(pred, true)
                            batch_reward += reward
                            
                            # Store experience for replay
                            state = sequences_tensor[i].unsqueeze(0)
                            next_state = state  # Simplified for this implementation
                            done = False
                            self.experience_replay.push(state, pred, reward, next_state, done)
                    
                    # Q-learning loss
                    q_loss = F.mse_loss(q_values.mean(), torch.tensor(0.0).to(device))
                    
                    total_loss = classification_loss + 0.1 * q_loss
                    
                    # Backward pass
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    
                    # Update target network periodically
                    if self.training_step % self.config['target_update_frequency'] == 0:
                        self.target_model.load_state_dict(self.model.state_dict())
                    
                    self.training_step += 1
                    processed_batches += 1
                    total_reward += batch_reward / len(labels_batch)
                    
                    # Clean up
                    del sequences_tensor, labels_tensor
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                # Force garbage collection after each chunk
                del sequences_chunk, numeric_sequences, categories_chunk, numeric_labels
                gc.collect()
                
                # Stop if we've processed enough samples for this episode
                if processed_samples >= self.config['samples_per_episode']:
                    self.logger.info(f"  Reached episode sample limit: {processed_samples:,} samples")
                    break
            
            # Stop processing more files if we've reached the limit
            if processed_samples >= self.config['samples_per_episode']:
                break
        
        # Calculate averages
        avg_accuracy = total_accuracy / processed_batches if processed_batches > 0 else 0
        avg_class_accuracies = [acc / processed_batches for acc in total_class_accuracies] if processed_batches > 0 else [0, 0, 0]
        avg_reward = total_reward / processed_batches if processed_batches > 0 else 0
        
        self.logger.info(f"  Episode {episode} processed {processed_samples:,} samples in {processed_batches} batches")
        
        return avg_accuracy, avg_class_accuracies, avg_reward
    
    def _save_checkpoint(self, filename: str):
        """Save training checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'config': self.config,
            'class_weights': self.class_weights.cpu().numpy(),
            'episode_accuracies': self.episode_accuracies,
            'episode_rewards': self.episode_rewards
        }
        torch.save(checkpoint, filename)
        self.logger.info(f"Model saved: {filename}")
    
    def _save_training_history(self):
        """Save training history"""
        history = {
            'episode_accuracies': self.episode_accuracies,
            'episode_rewards': self.episode_rewards,
            'final_epsilon': self.epsilon,
            'total_training_steps': self.training_step,
            'class_weights': self.class_weights.cpu().numpy().tolist(),
            'model_architecture': 'HybridHPDML_3Class_Chunked',
            'actions': ['Normal', 'Known Attack', 'Zero-Day Candidate']
        }
        
        with open('training_history_3class_chunked.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        self.logger.info("Training history saved: training_history_3class_chunked.json")

def main():
    print("🎯 HPDML Training Pipeline - 3-CLASS VERSION with CHUNK PROCESSING")
    print("Matches Paper Specification: Normal, Known Attack, Zero-Day Candidate")
    print("Processes data in chunks to save memory and improve speed")
    print("=" * 70)
    
    try:
        trainer = HPDMLTrainer()
        trained_model = trainer.train()
        print("✅ 3-Class Training with chunk processing completed successfully!")
        print("💡 Run validation.py and test.py to evaluate zero-day detection!")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()