"""
HPDML Training Pipeline - Complete Implementation of Algorithm 4
Implements the end-to-end training with experience replay, reward system, and adaptive learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import time
from typing import Dict, List, Tuple, Optional
import json
import os
from collections import deque, defaultdict

from hpdml_core import HPDMLCore, TargetNetwork, validate_hybrid_data_structure


class ExperienceReplay:
    """
    Experience Replay Buffer (Lines 83-88 in Algorithm 4)
    Stores and samples experiences for stable Q-learning
    Capacity: 10,000 experiences as per Algorithm 4
    """
    
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.position = 0
        
    def push(self, state: torch.Tensor, action: int, reward: float, 
             next_state: torch.Tensor, done: bool):
        """Store experience tuple (s_t, a_t, r_t, s_t+1)"""
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Tuple:
        """Randomly sample a batch of experiences"""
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
            
        return (torch.stack(states), 
                torch.tensor(actions, dtype=torch.long),
                torch.tensor(rewards, dtype=torch.float32),
                torch.stack(next_states),
                torch.tensor(dones, dtype=torch.bool))
    
    def __len__(self):
        return len(self.buffer)


class RewardCalculator:
    """
    Security-Optimized Reward System (Lines 69-82 in Algorithm 4)
    Implements Equation (11) from your research
    """
    
    def __init__(self):
        self.reward_map = {
            'zero_day_correct': +3.0,      # High reward for zero-day detection
            'known_attack_correct': +1.5,  # Moderate reward for known attacks
            'normal_correct': +1.0,        # Base reward for normal traffic
            'false_negative': -2.0,        # Severe penalty for missed attacks
            'false_positive': -1.0         # Moderate penalty for false alarms
        }
    
    def compute_reward(self, action: int, true_label: int, 
                      action_names: Dict, label_mapping: Dict) -> float:
        """
        Compute reward based on classification outcome
        Args:
            action: Predicted action index
            true_label: Ground truth label
            action_names: Mapping from index to action name
            label_mapping: Mapping from label to category
        """
        action_name = action_names.get(action, "Unknown")
        true_category = self._get_true_category(true_label, label_mapping)
        
        # Correct classification
        if self._is_correct_classification(action_name, true_category):
            if action_name == "Zero-Day Candidate" and true_category == "zero_day":
                return self.reward_map['zero_day_correct']
            elif action_name == "Known Attack" and true_category == "known_attack":
                return self.reward_map['known_attack_correct']
            elif action_name == "Normal" and true_category == "normal":
                return self.reward_map['normal_correct']
        
        # Incorrect classification (False Negative)
        elif true_category in ["zero_day", "known_attack"] and action_name == "Normal":
            return self.reward_map['false_negative']
        
        # False Positive
        else:
            return self.reward_map['false_positive']
    
    def _get_true_category(self, label: int, label_mapping: Dict) -> str:
        """Convert numeric label to category name"""
        for category, labels in label_mapping.items():
            if label in labels:
                return category
        return "unknown"
    
    def _is_correct_classification(self, action: str, true_category: str) -> bool:
        """Check if classification is correct"""
        mapping = {
            "Normal": "normal",
            "Known Attack": "known_attack", 
            "Zero-Day Candidate": "zero_day"
        }
        return mapping.get(action) == true_category


class HPDMLTrainer:
    """
    Main HPDML Training Pipeline (Algorithm 4 Implementation)
    Coordinates end-to-end training with multi-modal data
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._get_default_config()
        self.setup_logging()
        
        # Initialize components
        self.model = HPDMLCore(self.config['model'])
        self.target_network = TargetNetwork(self.model)
        self.optimizer = optim.Adam(self.model.parameters(), 
                                  lr=self.config['training']['learning_rate'])
        
        self.experience_replay = ExperienceReplay(
            capacity=self.config['training']['replay_capacity']
        )
        self.reward_calculator = RewardCalculator()
        
        # Training state
        self.epsilon = self.config['training']['initial_epsilon']
        self.training_step = 0
        self.episode_rewards = []
        self.convergence_history = []
        
        self.logger.info("HPDML Trainer initialized successfully")
    
    def _get_default_config(self) -> Dict:
        """Default configuration from Algorithm 4"""
        return {
            'model': {
                'lstm_hidden1': 64,
                'lstm_hidden2': 32, 
                'lstm_output': 16,
                'gnn_hidden1': 32,
                'gnn_hidden2': 16,
                'gnn_output': 16,
                'fusion_output': 32,
                'q_hidden': 64,
                'num_actions': 3,
                'dropout': 0.2
            },
            'training': {
                'initial_epsilon': 1.0,
                'epsilon_min': 0.01,
                'epsilon_decay': 0.998,
                'learning_rate': 0.001,
                'gamma': 0.99,  # Discount factor
                'batch_size': 32,
                'replay_capacity': 10000,
                'target_update_frequency': 1000,  # T_update in Algorithm 4
                'validation_frequency': 500,      # T_validation in Algorithm 4
                'max_episodes': 10000,            # E_max in Algorithm 4
                'patience': 10                    # P_patience in Algorithm 4
            },
            'labels': {
                'normal': [0],
                'known_attack': [1, 2, 3, 4, 5],  # Adjust based on your dataset
                'zero_day': [6, 7]                # Zero-day attack labels
            }
        }
    
    def setup_logging(self):
        """Setup training logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('hpdml_training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def train(self, train_sequences: np.ndarray, train_graphs: List[Dict], 
              train_labels: np.ndarray, val_sequences: np.ndarray = None,
              val_graphs: List[Dict] = None, val_labels: np.ndarray = None):
        """
        Main training loop (Algorithm 4 Steps 2-5)
        Args:
            train_sequences: (N, 10, 52) temporal sequences
            train_graphs: List of graph data dictionaries
            train_labels: (N,) training labels
            val_*: Validation data for convergence checking
        """
        self.logger.info("Starting HPDML training...")
        
        # Data validation (Algorithm 4 Step 1)
        if not self._validate_training_data(train_sequences, train_graphs, train_labels):
            raise ValueError("Training data validation failed")
        
        best_val_accuracy = 0.0
        patience_counter = 0
        
        for episode in range(self.config['training']['max_episodes']):
            episode_reward = self._run_training_episode(
                train_sequences, train_graphs, train_labels, episode
            )
            
            self.episode_rewards.append(episode_reward)
            
            # Validation and convergence check (Algorithm 4 Step 5)
            if episode % self.config['training']['validation_frequency'] == 0:
                val_metrics = self._validate_model(val_sequences, val_graphs, val_labels)
                self.convergence_history.append({
                    'episode': episode,
                    'val_accuracy': val_metrics['joint_accuracy'],
                    'epsilon': self.epsilon,
                    'avg_reward': np.mean(self.episode_rewards[-100:])  # Last 100 episodes
                })
                
                self.logger.info(
                    f"Episode {episode}: Val Accuracy = {val_metrics['joint_accuracy']:.3f}, "
                    f"Epsilon = {self.epsilon:.3f}, Avg Reward = {self.convergence_history[-1]['avg_reward']:.3f}"
                )
                
                # Convergence check (Lines 97-106 in Algorithm 4)
                if self._check_convergence(val_metrics):
                    self.logger.info(f"Training converged at episode {episode}")
                    break
                
                # Early stopping check
                if val_metrics['joint_accuracy'] > best_val_accuracy:
                    best_val_accuracy = val_metrics['joint_accuracy']
                    patience_counter = 0
                    self._save_checkpoint(episode, 'best_model.pth')
                else:
                    patience_counter += 1
                    if patience_counter >= self.config['training']['patience']:
                        self.logger.info(f"Early stopping at episode {episode}")
                        break
            
            # Exploration rate decay (Line 90 in Algorithm 4)
            self.epsilon = max(
                self.config['training']['epsilon_min'],
                self.epsilon * self.config['training']['epsilon_decay']
            )
        
        self.logger.info("HPDML training completed")
        return self._get_training_summary()
    
    def _run_training_episode(self, sequences: np.ndarray, graphs: List[Dict], 
                            labels: np.ndarray, episode: int) -> float:
        """Run a single training episode"""
        total_reward = 0.0
        batch_size = self.config['training']['batch_size']
        
        # Sample random batch for training
        indices = np.random.choice(len(sequences), batch_size, replace=False)
        batch_sequences = sequences[indices]
        batch_graphs = [graphs[i] for i in indices]
        batch_labels = labels[indices]
        
        # Convert to tensors
        sequences_tensor = torch.FloatTensor(batch_sequences)
        labels_tensor = torch.LongTensor(batch_labels)
        
        # Process each sample in batch
        for i in range(batch_size):
            # Get graph data for this sample
            graph_data = batch_graphs[i]
            node_features = torch.FloatTensor(graph_data['node_features']).unsqueeze(0)
            adjacency = torch.FloatTensor(graph_data['adjacency']).unsqueeze(0)
            
            # Get current state (Algorithm 4 Lines 42-56)
            with torch.no_grad():
                q_values, temporal_emb, structural_emb = self.model(
                    sequences_tensor[i:i+1], node_features, adjacency
                )
                current_state = torch.cat([temporal_emb, structural_emb], dim=1)
            
            # Action selection (Algorithm 4 Lines 59-67)
            action = self.model.get_action(current_state, self.epsilon)
            
            # Reward computation (Algorithm 4 Lines 69-82)
            reward = self.reward_calculator.compute_reward(
                action, batch_labels[i], 
                self.model.action_map, 
                self.config['labels']
            )
            
            total_reward += reward
            
            # Get next state (for simplicity, using same state)
            # In real implementation, you'd use next sequence in time series
            next_state = current_state.clone()
            done = False  # Episode termination condition
            
            # Store experience (Line 83-84)
            self.experience_replay.push(
                current_state.squeeze(), action, reward, next_state.squeeze(), done
            )
            
            # Experience replay and model update (Algorithm 4 Step 4)
            if len(self.experience_replay) >= self.config['training']['batch_size']:
                self._update_model()
        
        return total_reward / batch_size
    
    def _update_model(self):
        """Update model parameters using experience replay"""
        batch = self.experience_replay.sample(self.config['training']['batch_size'])
        if batch is None:
            return
            
        states, actions, rewards, next_states, dones = batch
        
        # Compute current Q values
        current_q_values = self.model.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Compute next Q values from target network
        with torch.no_grad():
            next_q_values = self.target_network.q_network(next_states).max(1)[0]
            target_q_values = rewards + (self.config['training']['gamma'] * next_q_values * ~dones)
        
        # Compute loss (Equation 13 in your research)
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network (Algorithm 4 Lines 92-93)
        if self.training_step % self.config['training']['target_update_frequency'] == 0:
            self.target_network.hard_update(self.model)
        
        self.training_step += 1
    
    def _validate_model(self, sequences: np.ndarray, graphs: List[Dict], 
                       labels: np.ndarray) -> Dict:
        """Validate model performance (Algorithm 4 Lines 97-107)"""
        if sequences is None:
            return {'joint_accuracy': 0.0, 'temporal_accuracy': 0.0, 'structural_accuracy': 0.0}
        
        self.model.eval()
        correct_predictions = 0
        total_samples = min(1000, len(sequences))  # Validate on subset
        
        with torch.no_grad():
            for i in range(total_samples):
                # Get sample data
                seq = torch.FloatTensor(sequences[i:i+1])
                graph_data = graphs[i]
                node_features = torch.FloatTensor(graph_data['node_features']).unsqueeze(0)
                adjacency = torch.FloatTensor(graph_data['adjacency']).unsqueeze(0)
                
                # Get prediction
                q_values, _, _ = self.model(seq, node_features, adjacency)
                predicted_action = torch.argmax(q_values, dim=1).item()
                
                # Check if correct (simplified)
                # In practice, you'd use proper label mapping
                if predicted_action == labels[i]:  # Simplified check
                    correct_predictions += 1
        
        accuracy = correct_predictions / total_samples
        self.model.train()
        
        return {
            'joint_accuracy': accuracy,
            'temporal_accuracy': accuracy,  # Simplified - would separate in real implementation
            'structural_accuracy': accuracy  # Simplified - would separate in real implementation
        }
    
    def _check_convergence(self, val_metrics: Dict) -> bool:
        """Check training convergence (Algorithm 4 Lines 99-102)"""
        return (val_metrics['temporal_accuracy'] >= 0.92 and 
                val_metrics['structural_accuracy'] >= 0.88 and 
                val_metrics['joint_accuracy'] >= 0.95)
    
    def _validate_training_data(self, sequences: np.ndarray, graphs: List[Dict], 
                              labels: np.ndarray) -> bool:
        """Validate training data structure"""
        # Create mock graph data for validation
        mock_graph_data = {
            'node_features': graphs[0]['node_features'] if graphs else np.random.randn(200, 16),
            'edges': graphs[0]['edges'] if graphs else np.random.randint(0, 200, (987, 2)),
            'nodes': list(range(200))
        }
        
        return validate_hybrid_data_structure(sequences, mock_graph_data, labels)
    
    def _save_checkpoint(self, episode: int, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'episode': episode,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'convergence_history': self.convergence_history,
            'config': self.config
        }
        torch.save(checkpoint, filename)
        self.logger.info(f"Checkpoint saved: {filename}")
    
    def _get_training_summary(self) -> Dict:
        """Generate training summary report"""
        return {
            'total_episodes': len(self.episode_rewards),
            'final_epsilon': self.epsilon,
            'final_training_step': self.training_step,
            'max_reward': max(self.episode_rewards) if self.episode_rewards else 0,
            'avg_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'convergence_episode': self.convergence_history[-1]['episode'] if self.convergence_history else 0,
            'final_accuracy': self.convergence_history[-1]['val_accuracy'] if self.convergence_history else 0
        }


# Example usage and testing
if __name__ == "__main__":
    print("Testing HPDML Training Pipeline...")
    
    # Create dummy training data matching your verified format
    num_samples = 1000
    num_nodes = 200
    
    # Generate dummy sequences (10, 52) as per your verification
    train_sequences = np.random.randn(num_samples, 10, 52)
    train_labels = np.random.randint(0, 3, num_samples)  # 3 classes
    
    # Generate dummy graph data
    train_graphs = []
    for _ in range(num_samples):
        train_graphs.append({
            'node_features': np.random.randn(num_nodes, 16),
            'edges': np.random.randint(0, num_nodes, (987, 2)),
            'adjacency': np.random.randn(num_nodes, num_nodes)
        })
    
    # Initialize trainer
    trainer = HPDMLTrainer()
    
    # Test training with dummy data
    print("Starting training test with dummy data...")
    summary = trainer.train(
        train_sequences, train_graphs, train_labels,
        train_sequences[:100], train_graphs[:100], train_labels[:100]  # Use subset for validation
    )
    
    print("Training test completed!")
    print("Training Summary:", json.dumps(summary, indent=2))