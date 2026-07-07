# correct_config_test.py
import torch
import numpy as np
from pathlib import Path
import pickle

def check_actual_config_structure():
    """Check what config structure the trainer actually expects"""
    print("=== Checking Actual Config Structure ===")
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        # Try to see what happens with minimal config
        print("Testing minimal config...")
        try:
            minimal_config = {'model': {}}
            trainer = HPDMLTrainer(config=minimal_config)
            print("✅ Works with minimal model config!")
            return trainer
        except Exception as e:
            print(f"Minimal config failed: {e}")
        
        # Try to find the actual config structure by looking at the code
        print("\nLooking for required config keys...")
        import hpdml_trainer
        with open('hpdml_trainer.py', 'r') as f:
            content = f.read()
            
        # Look for config access patterns
        import re
        config_accesses = re.findall(r"self\.config\['([^']+)'\]", content)
        unique_keys = set(config_accesses)
        print(f"Config keys accessed in trainer: {sorted(unique_keys)}")
        
        return None
        
    except Exception as e:
        print(f"Config check failed: {e}")
        return None

def create_correct_config():
    """Create the correct config structure based on the trainer requirements"""
    print("\n=== Creating Correct Config Structure ===")
    
    # Based on the HPDMLCore requirements and trainer usage
    config = {
        'model': {
            'temporal_input_dim': 52,
            'structural_input_dim': 52,
            'temporal_hidden_dim': 64,
            'structural_hidden_dim': 64,
            'fusion_hidden_dim': 32,
            'num_classes': 8,
            'num_actions': 4,
            'num_lstm_layers': 2,
            'dropout_rate': 0.2
        },
        'training': {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 2,  # Small for testing
            'experience_replay_capacity': 1000,
            'target_update_frequency': 100,
            'epsilon_start': 1.0,
            'epsilon_end': 0.1,
            'epsilon_decay': 0.995,
            'validation_interval': 5,
            'save_interval': 10
        },
        'data': {
            'sequence_length': 10,
            'data_dir': '/mnt/e/HPDML/zero-day-research/',
            'max_sequences_per_epoch': 10000  # Limit for testing
        },
        'logging': {
            'level': 'INFO',
            'log_file': 'hpdml_training.log'
        }
    }
    
    print("Config structure created:")
    for section, values in config.items():
        print(f"  {section}: {list(values.keys())}")
    
    return config

def test_with_correct_config():
    """Test HPDML with the correct config structure"""
    print("\n=== Testing with Correct Config ===")
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        config = create_correct_config()
        
        print("Initializing trainer...")
        trainer = HPDMLTrainer(config=config)
        print("✅ HPDMLTrainer initialized successfully!")
        
        # Test the model
        if hasattr(trainer, 'model'):
            print("✅ Model created successfully!")
            
            # Test forward pass
            sample_temporal = torch.randn(2, 10, 52)  # Small batch for testing
            sample_structural = torch.randn(2, 52)
            
            trainer.model.eval()
            with torch.no_grad():
                classifications, q_values, attention = trainer.model(sample_temporal, sample_structural)
                print(f"✅ Model forward pass successful!")
                print(f"   Classifications: {classifications.shape}")
                print(f"   Q-values: {q_values.shape}")
                print(f"   Attention weights: {attention.shape}")
        
        # Check other components
        if hasattr(trainer, 'experience_replay'):
            print("✅ Experience replay initialized!")
        
        if hasattr(trainer, 'reward_calculator'):
            print("✅ Reward calculator initialized!")
            
        if hasattr(trainer, 'optimizer'):
            print("✅ Optimizer initialized!")
        
        return trainer
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_final_test():
    """Final comprehensive test"""
    print("🎯 FINAL HPDML CONFIGURATION TEST")
    print("=" * 60)
    
    # First check what we need
    trainer_from_check = check_actual_config_structure()
    
    if trainer_from_check:
        print("\n✅ Success with minimal config!")
        return trainer_from_check
    
    # Otherwise use the detailed config
    trainer = test_with_correct_config()
    
    if trainer:
        print("\n" + "="*60)
        print("🚀 HPDML SYSTEM CONFIGURED CORRECTLY!")
        print("="*60)
        print("\n🎯 ALL SYSTEMS GO!")
        print("   The trainer is properly configured and ready for training.")
        print("   Your hybrid LSTM + GNN + Q-Learning model is initialized.")
        print("\n🚀 NEXT STEP:")
        print("   python hpdml_trainer.py")
        
    else:
        print("\n❌ Configuration failed - need to debug further")
    
    return trainer

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    
    trainer = run_final_test()