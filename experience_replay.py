"""
Experience Replay Buffer - Separate Implementation
Manages experience storage and sampling for stable Q-learning
Algorithm 4 Lines 83-88: Experience Storage
"""

import torch
import numpy as np
from collections import deque
from typing import Tuple, Optional
import random


class ExperienceReplay:
    """
    Experience Replay Buffer for HPDML Training
    Capacity: 10,000 experiences as per Algorithm 4 specification
    """
    
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.position = 0
        
    def push(self, state: torch.Tensor, action: int, reward: float, 
             next_state: torch.Tensor, done: bool):
        """
        Store experience tuple (s_t, a_t, r_t, s_t+1, done)
        Args:
            state: Current state tensor
            action: Action taken
            reward: Reward received
            next_state: Next state tensor  
            done: Whether episode terminated
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Optional[Tuple]:
        """
        Randomly sample a batch of experiences
        Args:
            batch_size: Number of experiences to sample
        Returns:
            Tuple of (states, actions, rewards, next_states, dones) or None if insufficient data
        """
        if len(self.buffer) < batch_size:
            return None
            
        # Sample random batch
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = [], [], [], [], []
        
        for experience in batch:
            state, action, reward, next_state, done = experience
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
    
    def clear(self):
        """Clear the experience buffer"""
        self.buffer.clear()
        self.position = 0
    
    def get_size(self) -> int:
        """Get current buffer size"""
        return len(self.buffer)
    
    def get_capacity(self) -> int:
        """Get buffer capacity"""
        return self.capacity
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough experiences for sampling"""
        return len(self.buffer) >= batch_size
    
    def get_statistics(self) -> dict:
        """Get buffer statistics"""
        if not self.buffer:
            return {}
            
        rewards = [exp[2] for exp in self.buffer]  # Extract rewards
        return {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'fill_ratio': len(self.buffer) / self.capacity,
            'avg_reward': np.mean(rewards),
            'min_reward': min(rewards),
            'max_reward': max(rewards)
        }
    
    def __len__(self):
        return len(self.buffer)
    
    def __repr__(self):
        stats = self.get_statistics()
        return (f"ExperienceReplay(capacity={self.capacity}, size={stats.get('size', 0)}, "
                f"fill_ratio={stats.get('fill_ratio', 0):.2f})")


class PrioritizedExperienceReplay(ExperienceReplay):
    """
    Enhanced Experience Replay with prioritization
    Samples important experiences more frequently for faster learning
    """
    
    def __init__(self, capacity: int = 10000, alpha: float = 0.6, beta: float = 0.4):
        super().__init__(capacity)
        self.alpha = alpha  # Prioritization exponent
        self.beta = beta    # Importance sampling exponent
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
        
    def push(self, state: torch.Tensor, action: int, reward: float, 
             next_state: torch.Tensor, done: bool):
        """Store experience with maximum priority"""
        super().push(state, action, reward, next_state, done)
        self.priorities.append(self.max_priority)
        
    def sample(self, batch_size: int) -> Optional[Tuple]:
        """Sample batch with prioritization"""
        if len(self.buffer) < batch_size:
            return None
            
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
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
                torch.tensor(dones, dtype=torch.bool),
                torch.tensor(weights, dtype=torch.float32),
                indices)
    
    def update_priorities(self, indices: list, priorities: list):
        """Update priorities for sampled experiences"""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)


# Example usage and testing
if __name__ == "__main__":
    print("Testing Experience Replay Buffer...")
    
    # Test basic experience replay
    replay = ExperienceReplay(capacity=1000)
    
    # Add some dummy experiences
    for i in range(100):
        state = torch.randn(32)  # State vector
        action = i % 3           # Action index
        reward = float(i % 5)    # Reward
        next_state = torch.randn(32)  # Next state
        done = i % 10 == 0       # Done flag
        
        replay.push(state, action, reward, next_state, done)
    
    print(f"Buffer size: {len(replay)}")
    print(f"Buffer statistics: {replay.get_statistics()}")
    
    # Test sampling
    batch = replay.sample(32)
    if batch:
        states, actions, rewards, next_states, dones = batch
        print(f"Sampled batch - States: {states.shape}, Actions: {actions.shape}")
    
    # Test prioritized replay
    prioritized_replay = PrioritizedExperienceReplay(capacity=500)
    print(f"Prioritized replay: {prioritized_replay}")
    
    print("Experience Replay test completed successfully!")