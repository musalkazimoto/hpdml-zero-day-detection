"""
HPDML Training Pipeline - FIXED LABEL CONVERSION
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import logging
import time
from typing import Dict, List, Tuple, Optional
import json
import os
from collections import deque
import gc
from pathlib import Path
import pickle

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Using device: {device}")

class TemporalFeatureExtractor(nn.Module):
    """LSTM-based temporal feature extractor without attention"""
    def __init__(self, input_dim: int = 52, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3):
        super(TemporalFeatureExtractor, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, (hidden, cell) = self.lstm(x)
        forward_hidden = hidden[-2, :, :]
        backward_hidden = hidden[-1, :, :]
        context_vector = torch.cat([forward_hidden, backward_hidden], dim=1)
        return context_vector

class GraphFeatureExtractor(nn.Module):
    """Graph feature extractor using MLP approach"""
    def __init__(self, node_features: int = 52, hidden_dim: int = 128, output_dim: int = 64, dropout: float = 0.3):
        super(GraphFeatureExtractor, self).__init__()
        self.graph_processor = nn.Sequential(
            nn.Linear(node_features, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim), nn.ReLU()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x.shape) == 2:
            node_features = self.graph_processor(x)
            graph_features = node_features.mean(dim=0, keepdim=True)
        else:
            batch_size, num_nodes, num_features = x.shape
            node_features = self.graph_processor(x.view(-1, num_features))
            node_features = node_features.view(batch_size, num_nodes, -1)
            graph_features = node_features.mean(dim=1)
        return graph_features

class QNetwork(nn.Module):
    """Q-Network for reinforcement learning"""
    def __init__(self, state_dim: int, action_dim: int = 3, hidden_dim: int = 256):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class HybridHPDML(nn.Module):
    """Hybrid HPDML Model combining LSTM, GNN, and Q-Learning"""
    def __init__(self, temporal_input_dim: int = 52, graph_node_features: int = 52,
                 temporal_hidden_dim: int = 128, graph_hidden_dim: int = 128,
                 q_hidden_dim: int = 256, num_actions: int = 3, dropout: float = 0.3):
        super(HybridHPDML, self).__init__()
        
        self.temporal_extractor = TemporalFeatureExtractor(temporal_input_dim, temporal_hidden_dim, dropout=dropout)
        self.graph_extractor = GraphFeatureExtractor(graph_node_features, graph_hidden_dim, output_dim=64, dropout=dropout)
        
        fusion_input_dim = temporal_hidden_dim * 2 + 64
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_input_dim, q_hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(q_hidden_dim, q_hidden_dim // 2), nn.ReLU()
        )
        
        self.q_network = QNetwork(q_hidden_dim // 2, num_actions, q_hidden_dim)
        self.classifier = nn.Linear(q_hidden_dim // 2, 3)  # CHANGED: 3 classes for your data
        
    def forward(self, temporal_data: torch.Tensor, graph_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        temporal_features = self.temporal_extractor(temporal_data)
        graph_features = self.graph_extractor(graph_data)
        
        if graph_features.shape[0] == 1 and temporal_features.shape[0] > 1:
            graph_features = graph_features.repeat(temporal_features.shape[0], 1)
        
        combined_features = torch.cat([temporal_features, graph_features], dim=1)
        fused_features = self.fusion_layer(combined_features)
        
        q_values = self.q_network(fused_features)
        classification_logits = self.classifier(fused_features)
        
        return q_values, classification_logits
    
    def get_action(self, state: torch.Tensor, epsilon: float) -> int:
        if np.random.random() < epsilon:
            return np.random.randint(0, 3)
        else:
            with torch.no_grad():
                q_values = self.q_network(state)
                return torch.argmax(q_values, dim=1).item()

class ExperienceReplay:
    def __init__(self, capacity: int = 10000):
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

class RewardCalculator:
    def __init__(self):
        self.reward_map = {
            'zero_day_correct': 3.0, 'known_attack_correct': 1.5, 'normal_correct': 1.0,
            'false_negative': -2.0, 'false_positive': -1.0
        }
    
    def compute_reward(self, action: int, true_label: int) -> float:
        # FIXED: Use the actual numeric labels (0, 1, 2) from conversion
        if action == true_label:
            if action == 2:  # Zero-Day
                return self.reward_map['zero_day_correct']
            elif action == 1:  # Known Attack
                return self.reward_map['known_attack_correct']
            else:  # Normal
                return self.reward_map['normal_correct']
        elif true_label in [1, 2] and action == 0:  # False Negative
            return self.reward_map['false_negative']
        else:  # False Positive
            return self.reward_map['false_positive']

class HPDMLTrainer:
    def __init__(self, data_dir: str = "/mnt/e/HPDML/zero-day-research/"):
        self.data_dir = Path(data_dir)
        self.setup_logging()
        
        # Training configuration
        self.config = {
            'initial_epsilon': 1.0, 'epsilon_min': 0.01, 'epsilon_decay': 0.995,
            'learning_rate': 0.001, 'gamma': 0.99, 'batch_size': 32,
            'replay_capacity': 10000, 'target_update_frequency': 100,
            'max_episodes': 50, 'patience': 10  # Reduced for testing
        }
        
        # Initialize components
        self.model = HybridHPDML().to(device)
        self.target_model = HybridHPDML().to(device)
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.config['learning_rate'])
        self.experience_replay = ExperienceReplay(self.config['replay_capacity'])
        self.reward_calculator = RewardCalculator()
        
        self.epsilon = self.config['initial_epsilon']
        self.training_step = 0
        self.episode_rewards = []
        
        self.logger.info("HPDML Trainer initialized successfully")
    
    def setup_logging(self):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                           handlers=[logging.FileHandler('hpdml_training.log'), logging.StreamHandler()])
        self.logger = logging.getLogger(__name__)
    
    def safe_numpy_load(self, file_path: Path):
        try:
            return np.load(file_path, allow_pickle=True)
        except Exception as e:
            self.logger.error(f"Failed to load {file_path}: {e}")
            return None
    
    def extract_numeric_features(self, sequences_chunk):
        if sequences_chunk is None:
            return None
        numeric_sequences = []
        for sequence in sequences_chunk:
            numeric_sequence = []
            for timestep in sequence:
                numeric_timestep = []
                for feature in timestep:
                    if isinstance(feature, (int, float, np.number)):
                        numeric_timestep.append(float(feature))
                    elif isinstance(feature, str):
                        try: numeric_timestep.append(float(feature))
                        except: numeric_timestep.append(0.0)
                    else: numeric_timestep.append(0.0)
                while len(numeric_timestep) < 52: numeric_timestep.append(0.0)
                if len(numeric_timestep) > 52: numeric_timestep = numeric_timestep[:52]
                numeric_sequence.append(numeric_timestep)
            numeric_sequences.append(numeric_sequence)
        return np.array(numeric_sequences, dtype=np.float32)
    
    def convert_labels_to_numeric(self, labels_chunk):
        """FIXED LABEL CONVERSION - Based on your actual labels"""
        if labels_chunk is None:
            return None
        
        numeric_labels = []
        for label in labels_chunk:
            label_str = str(label).upper()
            
            # Map based on your actual labels
            if label_str == 'BENIGN':
                numeric_labels.append(0)  # Normal
            elif label_str in ['HEARTBLEED']:  # Zero-day attacks
                numeric_labels.append(2)  # Zero-Day
            else:  # Known attacks: Bot, Brute_Force, DDoS, DoS, PortScan
                numeric_labels.append(1)  # Known Attack
        
        numeric_labels = np.array(numeric_labels, dtype=np.int64)
        
        # DEBUG: Print label distribution
        unique, counts = np.unique(numeric_labels, return_counts=True)
        self.logger.info(f"Label distribution - Normal: {counts[0] if 0 in unique else 0}, "
                        f"Known Attack: {counts[1] if 1 in unique else 0}, "
                        f"Zero-Day: {counts[2] if 2 in unique else 0}")
        
        return numeric_labels
    
    def load_graph_data(self, dataset_type: str):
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
    
    def get_sequence_chunk_files(self, dataset_type: str):
        sequences_dir = self.data_dir / 'sequences'
        chunk_files = list(sequences_dir.glob(f'{dataset_type}_sequences_chunk_*.npy'))
        return sorted(chunk_files, key=lambda x: int(x.stem.split('_')[-1]))
    
    def train(self):
        self.logger.info("Starting HPDML training...")
        
        train_graph_nodes = self.load_graph_data('training')
        val_graph_nodes = self.load_graph_data('validation')
        
        best_accuracy = 0.0
        patience_counter = 0
        
        for episode in range(self.config['max_episodes']):
            episode_reward = self._run_training_episode(train_graph_nodes, episode)
            self.episode_rewards.append(episode_reward)
            
            if episode % 5 == 0:  # Validate more frequently
                val_accuracy = self._validate(val_graph_nodes)
                
                self.logger.info(f"Episode {episode}: Val Accuracy = {val_accuracy:.3f}, "
                               f"Epsilon = {self.epsilon:.3f}, Reward = {episode_reward:.3f}")
                
                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    patience_counter = 0
                    self._save_checkpoint(episode, 'best_model.pth')
                else:
                    patience_counter += 1
                    if patience_counter >= self.config['patience']:
                        self.logger.info(f"Early stopping at episode {episode}")
                        break
            
            self.epsilon = max(self.config['epsilon_min'], self.epsilon * self.config['epsilon_decay'])
        
        self.logger.info("Training completed!")
        return self._get_training_summary()
    
    def _run_training_episode(self, graph_nodes: torch.Tensor, episode: int) -> float:
        total_reward = 0.0
        processed_samples = 0
        
        chunk_files = self.get_sequence_chunk_files('training')
        chunks_to_process = min(1, len(chunk_files))  # Process only 1 chunk for speed
        
        for chunk_idx, chunk_file in enumerate(chunk_files[:chunks_to_process]):
            self.logger.info(f"  Processing chunk {chunk_idx + 1}/{chunks_to_process}")
            
            sequences_chunk = self.safe_numpy_load(chunk_file)
            labels_file = chunk_file.parent / f"{chunk_file.stem.replace('sequences', 'labels')}.npy"
            labels_chunk = self.safe_numpy_load(labels_file)
            
            if sequences_chunk is None or labels_chunk is None:
                continue
            
            # Convert labels with fixed mapping
            numeric_labels = self.convert_labels_to_numeric(labels_chunk)
            if numeric_labels is None:
                continue
            
            numeric_sequences = self.extract_numeric_features(sequences_chunk)
            if numeric_sequences is None:
                continue
            
            # Process smaller batches
            batch_size = min(16, len(numeric_sequences))  # Smaller batches
            indices = np.random.permutation(len(numeric_sequences))
            
            for start_idx in range(0, len(numeric_sequences), batch_size):
                end_idx = min(start_idx + batch_size, len(numeric_sequences))
                batch_indices = indices[start_idx:end_idx]
                
                if len(batch_indices) < 2: continue
                
                sequences_batch = numeric_sequences[batch_indices]
                labels_batch = numeric_labels[batch_indices]
                
                sequences_tensor = torch.tensor(sequences_batch, dtype=torch.float32).to(device)
                
                for i in range(len(sequences_batch)):
                    with torch.no_grad():
                        q_values, _ = self.model(sequences_tensor[i:i+1], graph_nodes.unsqueeze(0))
                        current_state = self.model.fusion_layer(
                            torch.cat([self.model.temporal_extractor(sequences_tensor[i:i+1]),
                                      self.model.graph_extractor(graph_nodes.unsqueeze(0))], dim=1)
                        )
                    
                    action = self.model.get_action(current_state, self.epsilon)
                    reward = self.reward_calculator.compute_reward(action, labels_batch[i])
                    total_reward += reward
                    
                    next_state = current_state.clone()
                    done = False
                    self.experience_replay.push(current_state.squeeze(), action, reward, next_state.squeeze(), done)
                    
                    if len(self.experience_replay) >= self.config['batch_size']:
                        self._update_model()
                    
                    processed_samples += 1
                
                del sequences_tensor
                gc.collect()
            
            del sequences_chunk, numeric_sequences, labels_chunk, numeric_labels
            gc.collect()
        
        avg_reward = total_reward / processed_samples if processed_samples > 0 else 0
        return avg_reward
    
    def _update_model(self):
        batch = self.experience_replay.sample(self.config['batch_size'])
        if batch is None: return
        
        states, actions, rewards, next_states, dones = batch
        current_q_values = self.model.q_network(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_q_values = self.target_model.q_network(next_states).max(1)[0]
            target_q_values = rewards + (self.config['gamma'] * next_q_values * ~dones)
        
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        if self.training_step % self.config['target_update_frequency'] == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        self.training_step += 1
    
    def _validate(self, graph_nodes: torch.Tensor) -> float:
        self.model.eval()
        correct_predictions = 0
        total_samples = 0
        
        chunk_files = self.get_sequence_chunk_files('validation')
        chunks_to_process = min(1, len(chunk_files))
        
        with torch.no_grad():
            for chunk_file in chunk_files[:chunks_to_process]:
                sequences_chunk = self.safe_numpy_load(chunk_file)
                labels_file = chunk_file.parent / f"{chunk_file.stem.replace('sequences', 'labels')}.npy"
                labels_chunk = self.safe_numpy_load(labels_file)
                
                if sequences_chunk is None or labels_chunk is None: continue
                
                numeric_labels = self.convert_labels_to_numeric(labels_chunk)
                if numeric_labels is None: continue
                
                numeric_sequences = self.extract_numeric_features(sequences_chunk)
                if numeric_sequences is None: continue
                
                # Process in smaller batches for validation too
                batch_size = 32
                for start_idx in range(0, len(numeric_sequences), batch_size):
                    end_idx = min(start_idx + batch_size, len(numeric_sequences))
                    
                    sequences_batch = numeric_sequences[start_idx:end_idx]
                    labels_batch = numeric_labels[start_idx:end_idx]
                    
                    sequences_tensor = torch.tensor(sequences_batch, dtype=torch.float32).to(device)
                    _, classification_logits = self.model(sequences_tensor, 
                                                        graph_nodes.unsqueeze(0).repeat(len(sequences_batch), 1, 1))
                    predictions = torch.argmax(classification_logits, dim=1).cpu().numpy()
                    correct_predictions += (predictions == labels_batch).sum()
                    total_samples += len(labels_batch)
                    
                    del sequences_tensor
                    gc.collect()
                
                del sequences_chunk, numeric_sequences
                gc.collect()
        
        self.model.train()
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
        return accuracy
    
    def _save_checkpoint(self, episode: int, filename: str):
        checkpoint = {
            'episode': episode, 'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(), 'epsilon': self.epsilon,
            'training_step': self.training_step, 'config': self.config
        }
        torch.save(checkpoint, filename)
        self.logger.info(f"Checkpoint saved: {filename}")
    
    def _get_training_summary(self) -> Dict:
        return {
            'total_episodes': len(self.episode_rewards), 'final_epsilon': self.epsilon,
            'max_reward': max(self.episode_rewards) if self.episode_rewards else 0,
            'avg_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0
        }

def main():
    print("🎯 HPDML Training Pipeline - FIXED LABEL CONVERSION")
    print("=" * 60)
    
    try:
        trainer = HPDMLTrainer(data_dir="/mnt/e/HPDML/zero-day-research/")
        summary = trainer.train()
        print("\n✅ Training completed successfully!")
        print("Training Summary:", json.dumps(summary, indent=2))
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()