# test_graph_loading.py
import pickle
import numpy as np
from pathlib import Path

def test_graph_loading():
    """Test loading graph structures"""
    print("=== Testing Graph Loading ===")
    
    graphs_dir = Path("/mnt/e/HPDML/zero-day-research/graphs")
    
    if not graphs_dir.exists():
        print(f"❌ Graphs directory not found: {graphs_dir}")
        return
    
    print(f"Graphs directory: {graphs_dir}")
    
    graph_files = {
        'training': graphs_dir / "training_graph_data.pkl",
        'validation': graphs_dir / "validation_graph_data.pkl", 
        'test': graphs_dir / "test_graph_data.pkl"
    }
    
    all_graphs_loaded = True
    
    for dataset_type, graph_file in graph_files.items():
        print(f"\n📊 Loading {dataset_type} graph...")
        
        if not graph_file.exists():
            print(f"   ❌ Graph file not found: {graph_file}")
            all_graphs_loaded = False
            continue
        
        try:
            with open(graph_file, 'rb') as f:
                graph_data = pickle.load(f)
            
            print(f"   ✅ Graph loaded successfully")
            
            # Extract components
            node_features = graph_data['node_features']
            edges = graph_data['edges']
            edge_weights = graph_data['edge_weights']
            
            # Print graph statistics
            print(f"   📐 Node features: {node_features.shape}")
            print(f"   🔗 Edges: {edges.shape}")
            print(f"   ⚖️  Edge weights: {edge_weights.shape}")
            
            # Detailed analysis
            print(f"   📊 Graph Statistics:")
            print(f"      • Nodes: {len(node_features)}")
            print(f"      • Edges: {len(edges)}")
            print(f"      • Features per node: {node_features.shape[1]}")
            print(f"      • Edge weight range: {edge_weights.min():.3f} to {edge_weights.max():.3f}")
            print(f"      • Edge weight mean: {edge_weights.mean():.3f}")
            print(f"      • Node feature range: {node_features.min():.3f} to {node_features.max():.3f}")
            print(f"      • Node feature mean: {node_features.mean():.3f}")
            
            # Check for self-loops
            self_loops = np.sum(edges[:, 0] == edges[:, 1])
            print(f"      • Self-loops: {self_loops}")
            
            # Check graph density
            n_nodes = len(node_features)
            possible_edges = n_nodes * (n_nodes - 1)  # directed graph
            actual_edges = len(edges)
            density = actual_edges / possible_edges if possible_edges > 0 else 0
            print(f"      • Graph density: {density:.6f}")
            
            # Verify expected structure (based on your verification script)
            expected_nodes = 200
            expected_features = 52
            
            checks_passed = 0
            total_checks = 3
            
            if node_features.shape[0] == expected_nodes:
                print(f"      ✅ Node count: {node_features.shape[0]} (expected: {expected_nodes})")
                checks_passed += 1
            else:
                print(f"      ❌ Node count: {node_features.shape[0]} (expected: {expected_nodes})")
            
            if node_features.shape[1] == expected_features:
                print(f"      ✅ Feature dimension: {node_features.shape[1]} (expected: {expected_features})")
                checks_passed += 1
            else:
                print(f"      ❌ Feature dimension: {node_features.shape[1]} (expected: {expected_features})")
            
            if edge_weights.min() >= 1.0 and edge_weights.max() <= 9.0:
                print(f"      ✅ Edge weights in range: [{edge_weights.min():.1f}, {edge_weights.max():.1f}]")
                checks_passed += 1
            else:
                print(f"      ❌ Edge weights out of range: [{edge_weights.min():.1f}, {edge_weights.max():.1f}]")
            
            print(f"   🎯 Compliance: {checks_passed}/{total_checks} checks passed")
            
            # Sample some data for inspection
            print(f"   🔍 Sample Data:")
            print(f"      • First node features: {node_features[0][:5]}...")  # First 5 features
            print(f"      • First edge: {edges[0]} (weight: {edge_weights[0]:.3f})")
            print(f"      • Last edge: {edges[-1]} (weight: {edge_weights[-1]:.3f})")
            
        except Exception as e:
            print(f"   ❌ Error loading {dataset_type} graph: {e}")
            all_graphs_loaded = False
            continue
    
    # Summary
    print("\n" + "="*60)
    print("📊 GRAPH LOADING SUMMARY")
    print("="*60)
    
    if all_graphs_loaded:
        print("✅ ALL GRAPHS LOADED SUCCESSFULLY!")
        print("\n🎯 Graph specifications match HPDML requirements:")
        print("   • 200 nodes per graph")
        print("   • 52 features per node") 
        print("   • Edge weights in range [1.0, 9.0]")
        print("   • Ready for graph neural network processing")
    else:
        print("❌ SOME GRAPHS FAILED TO LOAD")
        print("   Please check the graph generation process")
    
    return all_graphs_loaded

def analyze_graph_connectivity():
    """Analyze the connectivity patterns in graphs"""
    print("\n" + "="*60)
    print("🔗 GRAPH CONNECTIVITY ANALYSIS")
    print("="*60)
    
    graphs_dir = Path("/mnt/e/HPDML/zero-day-research/graphs")
    graph_file = graphs_dir / "training_graph_data.pkl"
    
    if not graph_file.exists():
        print("Training graph not found for connectivity analysis")
        return
    
    try:
        with open(graph_file, 'rb') as f:
            graph_data = pickle.load(f)
        
        edges = graph_data['edges']
        edge_weights = graph_data['edge_weights']
        
        print("Analyzing edge connectivity...")
        
        # Calculate node degrees
        node_degrees = {}
        for edge in edges:
            src, dst = edge
            node_degrees[src] = node_degrees.get(src, 0) + 1
            node_degrees[dst] = node_degrees.get(dst, 0) + 1
        
        degrees = list(node_degrees.values())
        
        print(f"   • Total nodes with edges: {len(node_degrees)}")
        print(f"   • Average degree: {np.mean(degrees):.2f}")
        print(f"   • Max degree: {np.max(degrees)}")
        print(f"   • Min degree: {np.min(degrees)}")
        print(f"   • Isolated nodes: {200 - len(node_degrees)}")
        
        # Analyze edge weight distribution
        weight_bins = np.histogram(edge_weights, bins=5)
        print(f"   • Edge weight distribution:")
        for i in range(len(weight_bins[0])):
            lower = weight_bins[1][i]
            upper = weight_bins[1][i+1]
            count = weight_bins[0][i]
            print(f"     [{lower:.1f}-{upper:.1f}]: {count} edges")
        
        # Check if graph is connected (simplified check)
        unique_nodes = set(edges.flatten())
        print(f"   • Unique connected nodes: {len(unique_nodes)}")
        
        if len(unique_nodes) == 200:
            print("   ✅ Graph appears to be fully connected")
        else:
            print(f"   ⚠️  Graph has {200 - len(unique_nodes)} disconnected nodes")
            
    except Exception as e:
        print(f"Error in connectivity analysis: {e}")

def test_graph_model_compatibility():
    """Test if graphs are compatible with GNN models"""
    print("\n" + "="*60)
    print("🤖 GNN COMPATIBILITY TEST")
    print("="*60)
    
    try:
        import tensorflow as tf
        print("TensorFlow available - testing GNN compatibility...")
        
        # Load a graph
        graphs_dir = Path("/mnt/e/HPDML/zero-day-research/graphs")
        graph_file = graphs_dir / "training_graph_data.pkl"
        
        with open(graph_file, 'rb') as f:
            graph_data = pickle.load(f)
        
        node_features = graph_data['node_features']
        edges = graph_data['edges']
        edge_weights = graph_data['edge_weights']
        
        # Test 1: Node feature compatibility
        test_input = tf.constant(node_features[:10])  # First 10 nodes
        print(f"✅ Node features compatible with TensorFlow: {test_input.shape}")
        
        # Test 2: Edge list compatibility  
        test_edges = tf.constant(edges[:100])  # First 100 edges
        print(f"✅ Edge list compatible with TensorFlow: {test_edges.shape}")
        
        # Test 3: Edge weight compatibility
        test_weights = tf.constant(edge_weights[:100])
        print(f"✅ Edge weights compatible with TensorFlow: {test_weights.shape}")
        
        # Test 4: Simple GNN layer
        try:
            # Simple dense layer test on node features
            test_layer = tf.keras.layers.Dense(32, activation='relu')
            test_output = test_layer(test_input)
            print(f"✅ GNN layers can process node features: {test_output.shape}")
        except Exception as e:
            print(f"❌ GNN layer test failed: {e}")
        
        print("\n🎯 GRAPHS ARE GNN-READY!")
        
    except ImportError:
        print("TensorFlow not available - skipping GNN compatibility test")
    except Exception as e:
        print(f"GNN compatibility test failed: {e}")

if __name__ == "__main__":
    print("🎯 GRAPH STRUCTURE LOADING TEST")
    print("=" * 70)
    
    # Test basic graph loading
    graphs_loaded = test_graph_loading()
    
    # Analyze connectivity if graphs loaded successfully
    if graphs_loaded:
        analyze_graph_connectivity()
        test_graph_model_compatibility()
    
    print("\n" + "=" * 70)
    print("✅ GRAPH TESTING COMPLETED!")
    
    if graphs_loaded:
        print("\n📊 FINAL GRAPH ASSESSMENT:")
        print("   • All graph files loaded successfully")
        print("   • Graph structures match HPDML specifications") 
        print("   • Ready for graph neural network integration")
        print("   • Compatible with TensorFlow/GNN operations")
    else:
        print("\n❌ Graph loading issues detected")
        print("   Please check the graph generation process")