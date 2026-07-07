# run_hpdml_final.py
import torch

def run_hpdml_with_correct_config():
    """Run HPDML with the correct config structure and proper dropout"""
    print("🚀 STARTING HPDML WITH CORRECT CONFIG")
    print("=" * 50)
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        # Exact config based on the analysis with proper dropout
        config = {
            'model': {
                'lstm_hidden1': 64,
                'lstm_hidden2': 32,
                'gnn_hidden1': 64,
                'gnn_hidden2': 32,
                'fusion_output': 32,
                'lstm_output': 32,
                'gnn_output': 32,
                'q_hidden': 16,
                'num_actions': 4,
                'dropout': 0.2,  # Fixed: must be float between 0-1
            },
            'training': {
                'learning_rate': 0.001,
                'batch_size': 32,
                'max_episodes': 10,  # You can increase this
                'replay_capacity': 1000,
                'target_update_frequency': 100,
                'initial_epsilon': 1.0,
                'epsilon_min': 0.1,
                'epsilon_decay': 0.995,
                'gamma': 0.99,
                'validation_frequency': 5,
                'patience': 10
            },
            'data': {
                'data_dir': '/mnt/e/HPDML/zero-day-research/'
            }
        }
        
        print("Initializing HPDML Trainer...")
        trainer = HPDMLTrainer(config=config)
        print("✅ Trainer initialized successfully!")
        
        # Test the model
        print("\n✅ Model components:")
        print(f"  • LSTM Branch: {trainer.model.lstm_branch}")
        print(f"  • GNN Branch: {trainer.model.gnn_branch}") 
        print(f"  • Fusion Network: {trainer.model.fusion_network}")
        print(f"  • Q Network: {trainer.model.q_network}")
        
        # Test forward pass
        sample_temporal = torch.randn(2, 10, 52)  # (batch, seq_len, features)
        sample_structural = torch.randn(2, 52)    # (batch, node_features)
        
        trainer.model.eval()
        with torch.no_grad():
            classifications, q_values, attention = trainer.model(sample_temporal, sample_structural)
            print(f"✅ Model forward pass successful!")
            print(f"  • Classifications: {classifications.shape}")
            print(f"  • Q-values: {q_values.shape}")
            print(f"  • Attention weights: {attention.shape}")
        
        print("\n🎯 STARTING TRAINING...")
        print("Training will use:")
        print(f"  • Sequences: 10.5M+ across 2,106 chunks")
        print(f"  • Graph data: 200 nodes with 52 features")
        print(f"  • Classes: 8 attack types")
        print(f"  • Batch size: {config['training']['batch_size']}")
        print(f"  • Learning rate: {config['training']['learning_rate']}")
        
        print("\n📝 Check progress in: hpdml_training.log")
        print("💾 Models will be saved automatically")
        
        # Start training
        trainer.train()
        
        print("✅ Training completed successfully!")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

def quick_config_test():
    """Quick test to verify the config works"""
    print("\n🔧 QUICK CONFIG TEST")
    print("=" * 30)
    
    try:
        from hpdml_trainer import HPDMLTrainer
        
        config = {
            'model': {
                'lstm_hidden1': 64,
                'lstm_hidden2': 32,
                'gnn_hidden1': 64,
                'gnn_hidden2': 32,
                'fusion_output': 32,
                'lstm_output': 32,
                'gnn_output': 32,
                'q_hidden': 16,
                'num_actions': 4,
                'dropout': 0.2,
            },
            'training': {
                'learning_rate': 0.001,
                'batch_size': 32,
                'max_episodes': 2,  # Very small for testing
                'replay_capacity': 100,
                'target_update_frequency': 10,
                'initial_epsilon': 1.0,
                'epsilon_min': 0.1,
                'epsilon_decay': 0.995,
                'gamma': 0.99,
                'validation_frequency': 1,
                'patience': 3
            },
            'data': {
                'data_dir': '/mnt/e/HPDML/zero-day-research/'
            }
        }
        
        print("Testing config initialization...")
        trainer = HPDMLTrainer(config=config)
        print("✅ Config works perfectly!")
        
        return trainer
        
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return None

if __name__ == "__main__":
    # First do a quick test
    trainer = quick_config_test()
    
    if trainer:
        print("\n" + "="*50)
        print("🎉 CONFIGURATION PERFECT! 🎉")
        print("="*50)
        
        response = input("\n🚀 Start full training? (y/n): ")
        if response.lower() in ['y', 'yes']:
            run_hpdml_with_correct_config()
        else:
            print("\nYou can run training later with: python run_hpdml_final.py")
    else:
        print("\n❌ Need to fix configuration first")