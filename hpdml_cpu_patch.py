# hpdml_auto_discover.py
import torch
import os
import inspect

# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''
torch.set_default_device('cpu')

def discover_trainer_interface():
    """Discover exactly how to use the HPDMLTrainer"""
    print("🔍 DISCOVERING TRAINER INTERFACE")
    print("=" * 50)
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        # Create minimal config
        config = {
            'model': {
                'lstm_hidden1': 32,
                'lstm_hidden2': 16,
                'gnn_hidden1': 32,
                'gnn_hidden2': 16,
                'fusion_output': 16,
                'lstm_output': 16,
                'gnn_output': 16,
                'q_hidden': 8,
                'num_actions': 4,
                'dropout': 0.0,
            },
            'training': {
                'learning_rate': 0.001,
                'batch_size': 8,
                'max_episodes': 2,
            }
        }
        
        print("Creating trainer instance...")
        trainer = HPDMLTrainer(config=config)
        
        print("\n✅ TRAINER CREATED SUCCESSFULLY!")
        
        # Discover all public methods
        methods = [method for method in dir(trainer) if not method.startswith('_')]
        print(f"\n📋 AVAILABLE METHODS: {methods}")
        
        # Check train method specifically
        if 'train' in methods:
            train_method = getattr(trainer, 'train')
            sig = inspect.signature(train_method)
            print(f"\n🎯 TRAIN METHOD SIGNATURE: {sig}")
            
            # Show parameter details
            print("\n📝 PARAMETER DETAILS:")
            for param_name, param in sig.parameters.items():
                print(f"  • {param_name}: {param}")
                
            return sig
        else:
            print("❌ No 'train' method found!")
            return None
            
    except Exception as e:
        print(f"❌ Discovery failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_with_discovered_interface():
    """Run training using the discovered interface"""
    print("\n" + "="*50)
    print("🚀 RUNNING WITH DISCOVERED INTERFACE")
    print("=" * 50)
    
    sig = discover_trainer_interface()
    
    if sig is None:
        print("❌ Cannot proceed without discovering interface")
        return
    
    # Based on the signature, prepare the appropriate call
    from hpdml_trainer import HPDMLTrainer
    import numpy as np
    
    # Minimal config
    config = {
        'model': {
            'lstm_hidden1': 32, 'lstm_hidden2': 16,
            'gnn_hidden1': 32, 'gnn_hidden2': 16,
            'fusion_output': 16, 'lstm_output': 16, 'gnn_output': 16,
            'q_hidden': 8, 'num_actions': 4, 'dropout': 0.0,
        },
        'training': {
            'learning_rate': 0.001, 'batch_size': 8, 'max_episodes': 2,
        }
    }
    
    trainer = HPDMLTrainer(config=config)
    
    # Prepare minimal test data based on parameter names
    param_names = list(sig.parameters.keys())
    print(f"\n🔧 PREPARING DATA FOR PARAMETERS: {param_names}")
    
    kwargs = {}
    
    # Create minimal test data
    if 'train_sequences' in param_names:
        kwargs['train_sequences'] = torch.randn(16, 10, 52)  # Small batch
    if 'train_graphs' in param_names:
        kwargs['train_graphs'] = torch.randn(16, 52)
    if 'train_labels' in param_names:
        kwargs['train_labels'] = torch.randint(0, 8, (16,))
    if 'val_sequences' in param_names:
        kwargs['val_sequences'] = torch.randn(8, 10, 52)  # Small validation
    if 'val_graphs' in param_names:
        kwargs['val_graphs'] = torch.randn(8, 52)
    if 'val_labels' in param_names:
        kwargs['val_labels'] = torch.randint(0, 8, (8,))
    
    print(f"\n📊 PREPARED DATA SHAPES:")
    for key, value in kwargs.items():
        print(f"  • {key}: {value.shape}")
    
    print(f"\n🎯 CALLING trainer.train() with: {list(kwargs.keys())}")
    
    try:
        trainer.train(**kwargs)
        print("✅ TRAINING SUCCESSFUL!")
    except Exception as e:
        print(f"❌ Training call failed: {e}")
        print("\n💡 This helps us understand the exact interface!")

if __name__ == "__main__":
    run_with_discovered_interface()