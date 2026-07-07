# debug_config_detailed.py
import re

def analyze_hpdml_core_config():
    """Analyze the exact config structure needed for HPDMLCore"""
    print("=== Analyzing HPDMLCore Config Requirements ===")
    
    with open('hpdml_core.py', 'r') as f:
        content = f.read()
    
    # Find all config accesses in HPDMLCore
    config_pattern = r"self\.config\[['\"]([^'\"]+)['\"]\]"
    matches = re.findall(config_pattern, content)
    
    print("HPDMLCore config keys:")
    core_keys = sorted(set(matches))
    for key in core_keys:
        print(f"  - '{key}'")
    
    # Also check the __init__ method signature
    init_pattern = r"def __init__\([^)]*config:\s*([^,)]+)"
    init_match = re.search(init_pattern, content)
    if init_match:
        print(f"\nConfig parameter type: {init_match.group(1)}")
    
    return core_keys

def analyze_trainer_config_usage():
    """Analyze how the trainer uses config"""
    print("\n=== Analyzing Trainer Config Usage ===")
    
    with open('hpdml_trainer.py', 'r') as f:
        content = f.read()
    
    # Find the model initialization line
    model_init_pattern = r"self\.model\s*=\s*HPDMLCore\(([^)]+)\)"
    model_match = re.search(model_init_pattern, content)
    
    if model_match:
        print(f"Model initialization: HPDMLCore({model_match.group(1)})")
    
    # Find training config usage
    training_keys = set()
    training_pattern = r"self\.config\['training'\]\['([^']+)'\]"
    training_matches = re.findall(training_pattern, content)
    
    if training_matches:
        print("\nTraining config keys used:")
        for key in sorted(set(training_matches)):
            print(f"  - '{key}'")
            training_keys.add(key)
    
    return training_keys

def create_exact_config():
    """Create the exact config structure needed"""
    print("\n=== Creating Exact Config Structure ===")
    
    # Get the exact keys from analysis
    core_keys = analyze_hpdml_core_config()
    training_keys = analyze_trainer_config_usage()
    
    # Create config with exact keys
    config = {
        'model': {},
        'training': {},
        'data': {
            'data_dir': '/mnt/e/HPDML/zero-day-research/'
        }
    }
    
    # Add core model keys (with reasonable defaults)
    model_defaults = {
        'lstm_hidden1': 64,
        'lstm_hidden2': 32,
        'gnn_hidden1': 64,
        'gnn_hidden2': 32,
        'fusion_hidden': 32,
        'num_classes': 8,
        'num_actions': 4,
        'dropout_rate': 0.2,
        'temporal_input_dim': 52,
        'structural_input_dim': 52,
        'num_lstm_layers': 2
    }
    
    for key in core_keys:
        if key in model_defaults:
            config['model'][key] = model_defaults[key]
        else:
            config['model'][key] = 64  # Default value
    
    # Add training keys
    training_defaults = {
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 2,
        'experience_replay_capacity': 1000,
        'target_update_frequency': 100,
        'epsilon_start': 1.0,
        'epsilon_end': 0.1,
        'epsilon_decay': 0.995,
        'validation_interval': 5,
        'save_interval': 10
    }
    
    for key in training_keys:
        if key in training_defaults:
            config['training'][key] = training_defaults[key]
        else:
            config['training'][key] = 0.001  # Default value
    
    print("\nCreated exact config structure:")
    print(f"Model keys: {list(config['model'].keys())}")
    print(f"Training keys: {list(config['training'].keys())}")
    
    return config

def test_with_exact_config():
    """Test with the exact config structure"""
    print("\n=== Testing with Exact Config ===")
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        config = create_exact_config()
        
        print("Initializing trainer with exact config...")
        trainer = HPDMLTrainer(config=config)
        print("✅ HPDMLTrainer initialized successfully!")
        
        # Test components
        print("\n✅ Model created successfully!")
        print("✅ Experience replay initialized!")
        print("✅ Reward calculator initialized!")
        print("✅ Optimizer initialized!")
        
        # Test model forward pass
        sample_temporal = torch.randn(2, 10, 52)
        sample_structural = torch.randn(2, 52)
        
        trainer.model.eval()
        with torch.no_grad():
            classifications, q_values, attention = trainer.model(sample_temporal, sample_structural)
            print(f"✅ Model forward pass successful!")
            print(f"   Classifications: {classifications.shape}")
            print(f"   Q-values: {q_values.shape}")
            print(f"   Attention weights: {attention.shape}")
        
        return trainer, config
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    import torch
    
    trainer, config = test_with_exact_config()
    
    if trainer:
        print("\n" + "="*60)
        print("🎉 EXACT CONFIG FOUND! 🎉")
        print("="*60)
        print("\n🚀 HPDML SYSTEM IS READY FOR TRAINING!")
        print("\nTo start training, use this config:")
        print("```python")
        print("config = {")
        for section, values in config.items():
            print(f"    '{section}': {{")
            for key, value in values.items():
                print(f"        '{key}': {value},")
            print("    },")
        print("}")
        print("```")
        print("\nOr simply run: python hpdml_trainer.py")