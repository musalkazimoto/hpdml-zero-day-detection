"""
HPDML Core Architecture - Main Model Integration
Implements the hybrid predictive dynamic machine learning model from Algorithm 4
Integrates LSTM (temporal), GNN (structural), and Q-Learning components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional
import logging

class LSTMBranch(nn.Module):
    """
    Temporal Feature Extraction Branch (LSTM)
    Processes sequential network flows to detect time-based attack patterns
    Input: X_seq ∈ R^(10×52) - 10 timesteps with 52 features each
    Output: 16-dimensional temporal embedding vector
    """
    
    def __init__(self, input_dim: int = 52, hidden_dim1: int = 64, 
                 hidden_dim2: int = 32, output_dim: int = 16, dropout: float = 0.2):
        super(LSTMBranch, self).__init__()
        
        self.lstm1 = nn.LSTM(input_dim, hidden_dim1, batch_first=True, dropout=dropout)
        self.lstm2 = nn.LSTM(hidden_dim1, hidden_dim2, batch_first=True, dropout=dropout)
        
        # Output layers with batch normalization
        self.batch_norm = nn.BatchNorm1d(hidden_dim2)
        self.dense = nn.Linear(hidden_dim2, output_dim)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize LSTM weights using Xavier initialization"""
        for name, param in self.lstm1.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
        for name, param in self.lstm2.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for LSTM branch
        Args:
            x: Input tensor of shape (batch_size, 10, 52)
        Returns:
            Temporal embedding of shape (batch_size, 16)
        """
        # First LSTM layer (return sequences for next layer)
        lstm1_out, (h1, c1) = self.lstm1(x)  # (batch_size, 10, 64)
        
        # Second LSTM layer (return only final output)
        lstm2_out, (h2, c2) = self.lstm2(lstm1_out)  # (batch_size, 10, 32)
        
        # Take the final timestep output
        final_output = lstm2_out[:, -1, :]  # (batch_size, 32)
        
        # Apply batch normalization and dense layer
        normalized = self.batch_norm(final_output)
        temporal_embedding = F.relu(self.dense(normalized))  # (batch_size, 16)
        
        return temporal_embedding


class GNNGranch(nn.Module):
    """
    Structural Feature Extraction Branch (GNN)
    Processes network graph to identify relational anomalies
    Input: Graph with node features (16 features per node)
    Output: 16-dimensional graph-level structural embedding
    """
    
    def __init__(self, node_feature_dim: int = 16, hidden_dim1: int = 32, 
                 hidden_dim2: int = 16, output_dim: int = 16):
        super(GNNGranch, self).__init__()
        
        # Graph convolutional layers (simplified implementation)
        # In practice, you might use PyTorch Geometric for more sophisticated GNNs
        self.graph_conv1 = nn.Linear(node_feature_dim, hidden_dim1)
        self.graph_conv2 = nn.Linear(hidden_dim1, hidden_dim2)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim2, output_dim)
        
        # Batch normalization layers
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim1)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim2)
    
    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for GNN branch (simplified message passing)
        Args:
            node_features: Node feature matrix (batch_size, num_nodes, 16)
            adjacency: Adjacency matrix (batch_size, num_nodes, num_nodes)
        Returns:
            Graph-level embedding of shape (batch_size, 16)
        """
        batch_size, num_nodes, _ = node_features.shape
        
        # First graph convolution with message passing
        # Simplified: A * X * W
        messages = torch.bmm(adjacency, node_features)  # (batch_size, num_nodes, 16)
        conv1_out = self.graph_conv1(messages)  # (batch_size, num_nodes, 32)
        conv1_out = self.batch_norm1(conv1_out.view(-1, conv1_out.size(-1))).view(batch_size, num_nodes, -1)
        conv1_out = F.relu(conv1_out)
        
        # Second graph convolution
        messages2 = torch.bmm(adjacency, conv1_out)  # (batch_size, num_nodes, 32)
        conv2_out = self.graph_conv2(messages2)  # (batch_size, num_nodes, 16)
        conv2_out = self.batch_norm2(conv2_out.view(-1, conv2_out.size(-1))).view(batch_size, num_nodes, -1)
        conv2_out = F.relu(conv2_out)
        
        # Global mean pooling (graph-level representation)
        graph_embedding = torch.mean(conv2_out, dim=1)  # (batch_size, 16)
        
        # Final projection
        structural_embedding = self.output_proj(graph_embedding)  # (batch_size, 16)
        
        return structural_embedding


class FusionNetwork(nn.Module):
    """
    Multi-Modal Feature Fusion Network
    Combines temporal and structural embeddings into unified state representation
    Input: 16D temporal + 16D structural = 32D concatenated
    Output: 32D fused state representation
    """
    
    def __init__(self, input_dim: int = 32, output_dim: int = 32):
        super(FusionNetwork, self).__init__()
        
        self.fusion_layer = nn.Linear(input_dim, output_dim)
        self.batch_norm = nn.BatchNorm1d(output_dim)
    
    def forward(self, temporal_embedding: torch.Tensor, structural_embedding: torch.Tensor) -> torch.Tensor:
        """
        Fuse temporal and structural embeddings
        Args:
            temporal_embedding: (batch_size, 16)
            structural_embedding: (batch_size, 16)
        Returns:
            Fused state representation (batch_size, 32)
        """
        # Concatenate embeddings
        concatenated = torch.cat([temporal_embedding, structural_embedding], dim=1)  # (batch_size, 32)
        
        # Fusion transformation (Equation 10)
        fused = self.fusion_layer(concatenated)  # (batch_size, 32)
        fused = self.batch_norm(fused)
        fused_state = F.relu(fused)
        
        return fused_state


class QNetwork(nn.Module):
    """
    Deep Q-Network for Reinforcement Learning Policy
    Learns optimal classification policy based on fused state representations
    Actions: {Normal, Known Attack, Zero-Day Candidate}
    """
    
    def __init__(self, state_dim: int = 32, hidden_dim: int = 64, num_actions: int = 3):
        super(QNetwork, self).__init__()
        
        self.q_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_actions)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize Q-network weights"""
        for layer in self.q_network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.1)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Compute Q-values for all actions given state
        Args:
            state: Fused state representation (batch_size, 32)
        Returns:
            Q-values for each action (batch_size, 3)
        """
        return self.q_network(state)


class HPDMLCore(nn.Module):
    """
    Main HPDML Model Architecture
    Integrates all components according to Algorithm 4 specifications
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super(HPDMLCore, self).__init__()
        
        # Default configuration (from Algorithm 4)
        self.config = config or {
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
        }
        
        # Initialize components
        self.lstm_branch = LSTMBranch(
            input_dim=52,
            hidden_dim1=self.config['lstm_hidden1'],
            hidden_dim2=self.config['lstm_hidden2'],
            output_dim=self.config['lstm_output'],
            dropout=self.config['dropout']
        )
        
        self.gnn_branch = GNNGranch(
            node_feature_dim=16,
            hidden_dim1=self.config['gnn_hidden1'],
            hidden_dim2=self.config['gnn_hidden2'],
            output_dim=self.config['gnn_output']
        )
        
        self.fusion_network = FusionNetwork(
            input_dim=32,  # 16 + 16
            output_dim=self.config['fusion_output']
        )
        
        self.q_network = QNetwork(
            state_dim=self.config['fusion_output'],
            hidden_dim=self.config['q_hidden'],
            num_actions=self.config['num_actions']
        )
        
        # Action mappings
        self.action_map = {
            0: "Normal",
            1: "Known Attack", 
            2: "Zero-Day Candidate"
        }
        
        self.reverse_action_map = {v: k for k, v in self.action_map.items()}
        
        # Logging
        self.logger = logging.getLogger(__name__)
    
    def forward(self, sequences: torch.Tensor, node_features: torch.Tensor, 
                adjacency: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Complete forward pass through HPDML architecture
        Args:
            sequences: Temporal sequences (batch_size, 10, 52)
            node_features: Graph node features (batch_size, num_nodes, 16)  
            adjacency: Graph adjacency matrix (batch_size, num_nodes, num_nodes)
        Returns:
            q_values: Q-values for each action (batch_size, 3)
            temporal_embedding: LSTM output (batch_size, 16)
            structural_embedding: GNN output (batch_size, 16)
        """
        # Temporal feature extraction (Lines 44-47 in Algorithm 4)
        temporal_embedding = self.lstm_branch(sequences)
        
        # Structural feature extraction (Lines 48-53 in Algorithm 4)  
        structural_embedding = self.gnn_branch(node_features, adjacency)
        
        # Multi-modal fusion (Lines 55-56 in Algorithm 4)
        fused_state = self.fusion_network(temporal_embedding, structural_embedding)
        
        # Q-value computation (Policy network)
        q_values = self.q_network(fused_state)
        
        return q_values, temporal_embedding, structural_embedding
    
    def get_action(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        """
        Select action using ε-greedy policy (Lines 59-67 in Algorithm 4)
        Args:
            state: Fused state representation
            epsilon: Exploration rate
        Returns:
            action: Selected action index
        """
        if np.random.random() < epsilon:
            # Exploration: random action
            return np.random.randint(self.config['num_actions'])
        else:
            # Exploitation: best action based on Q-values
            with torch.no_grad():
                q_values = self.q_network(state)
                return torch.argmax(q_values, dim=1).item()
    
    def get_action_name(self, action_idx: int) -> str:
        """Convert action index to human-readable name"""
        return self.action_map.get(action_idx, "Unknown")
    
    def get_action_index(self, action_name: str) -> int:
        """Convert action name to index"""
        return self.reverse_action_map.get(action_name, -1)


class TargetNetwork(nn.Module):
    """
    Target Network for Stable Q-Learning
    Periodic updates from main Q-network (Lines 92-93 in Algorithm 4)
    """
    
    def __init__(self, main_network: HPDMLCore):
        super(TargetNetwork, self).__init__()
        self.q_network = QNetwork(
            state_dim=main_network.config['fusion_output'],
            hidden_dim=main_network.config['q_hidden'],
            num_actions=main_network.config['num_actions']
        )
        self.hard_update(main_network)
    
    def hard_update(self, main_network: HPDMLCore):
        """Copy weights from main network (θ⁻ ← θ)"""
        self.q_network.load_state_dict(main_network.q_network.state_dict())
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.q_network(state)


def validate_hybrid_data_structure(sequences: np.ndarray, graph_data: Dict, 
                                 labels: np.ndarray) -> bool:
    """
    Data validation function (Lines 1-21 in Algorithm 4)
    Ensures input compatibility with both LSTM and GNN requirements
    """
    try:
        # Check sequence shape
        if sequences.shape[1:] != (10, 52):
            raise ValueError(f"Invalid sequence shape: {sequences.shape}, expected (N, 10, 52)")
        
        # Check graph structure
        if not validate_graph_structure(graph_data):
            raise ValueError("Invalid graph structure")
        
        # Check labels
        if len(labels.shape) != 1:
            raise ValueError(f"Invalid label shape: {labels.shape}, expected (N,)")
        
        return True
        
    except Exception as e:
        logging.error(f"Data validation failed: {e}")
        return False


def validate_graph_structure(graph_data: Dict) -> bool:
    """
    Validate graph structure (Lines 12-20 in Algorithm 4)
    """
    required_keys = ['nodes', 'edges', 'node_features']
    
    if not all(key in graph_data for key in required_keys):
        return False
    
    try:
        node_features = graph_data['node_features']
        edges = graph_data['edges']
        
        if len(node_features.shape) != 2:
            return False
        if len(edges.shape) != 2 or edges.shape[1] != 2:
            return False
        
        return True
        
    except:
        return False


# Example usage and testing
if __name__ == "__main__":
    # Test the HPDML core architecture
    model = HPDMLCore()
    
    # Create dummy data matching your verified format
    batch_size = 32
    num_nodes = 200  # From your graph verification
    
    sequences = torch.randn(batch_size, 10, 52)  # (10, 52) sequences
    node_features = torch.randn(batch_size, num_nodes, 16)  # 16 node features
    adjacency = torch.randn(batch_size, num_nodes, num_nodes)  # Adjacency matrix
    
    print("Testing HPDML Core Architecture...")
    print(f"Input sequences: {sequences.shape}")
    print(f"Node features: {node_features.shape}")
    print(f"Adjacency: {adjacency.shape}")
    
    # Forward pass
    q_values, temporal_emb, structural_emb = model(sequences, node_features, adjacency)
    
    print(f"Q-values: {q_values.shape}")
    print(f"Temporal embedding: {temporal_emb.shape}")
    print(f"Structural embedding: {structural_emb.shape}")
    print(f"Available actions: {model.action_map}")
    
    # Test action selection
    state = torch.randn(1, 32)
    action = model.get_action(state, epsilon=0.1)
    print(f"Selected action: {action} -> {model.get_action_name(action)}")
    
    print("HPDML Core Architecture test completed successfully!")