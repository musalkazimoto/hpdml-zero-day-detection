# inspect_trainer_params.py
import inspect
from hpdml_trainer import HPDMLTrainer

def inspect_trainer_parameters():
    """Inspect the actual parameters of HPDMLTrainer"""
    print("=== Inspecting HPDMLTrainer Parameters ===")
    
    # Get the constructor signature
    sig = inspect.signature(HPDMLTrainer.__init__)
    print("HPDMLTrainer.__init__ parameters:")
    
    for param_name, param in sig.parameters.items():
        if param_name != 'self':
            print(f"  {param_name}: {param}")
    
    # Check if there's a docstring that shows parameters
    if HPDMLTrainer.__init__.__doc__:
        print("\nDocstring:")
        print(HPDMLTrainer.__init__.__doc__)

def test_trainer_with_correct_params():
    """Test trainer with correct parameters"""
    print("\n=== Testing HPDMLTrainer with Correct Parameters ===")
    
    try:
        # Try common parameter names based on your architecture
        trainer = HPDMLTrainer()
        print("✅ HPDMLTrainer initialized with default parameters!")
        return trainer
    except TypeError as e:
        print(f"Default init failed: {e}")
    
    try:
        # Try with data directory
        trainer = HPDMLTrainer(data_dir="/mnt/e/HPDML/zero-day-research/")
        print("✅ HPDMLTrainer initialized with data_dir!")
        return trainer
    except TypeError as e:
        print(f"Data dir init failed: {e}")
    
    try:
        # Try with minimal parameters
        trainer = HPDMLTrainer(
            temporal_dim=52,
            structural_dim=52,
            num_classes=8
        )
        print("✅ HPDMLTrainer initialized with dimension parameters!")
        return trainer
    except TypeError as e:
        print(f"Dimension init failed: {e}")
    
    return None

if __name__ == "__main__":
    inspect_trainer_parameters()
    trainer = test_trainer_with_correct_params()
    
    if trainer:
        print("\n🎉 Trainer initialized successfully!")
        # Check available methods
        methods = [method for method in dir(trainer) if not method.startswith('_')]
        print(f"Available methods: {methods}")
    else:
        print("\n❌ Could not initialize trainer with any parameters")