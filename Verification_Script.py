"""
Verification Script for Table 3.6 Compliance
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

def verify_table3_compliance():
    print("🔍 VERIFYING TABLE 3.6 COMPLIANCE")
    print("=" * 70)
    
    # Load sequence data
    seq_dir = Path("./sequences")
    
    # Check sequence counts
    try:
        train_seqs = np.load(seq_dir / "training_sequences.npy")
        val_seqs = np.load(seq_dir / "validation_sequences.npy") 
        test_seqs = np.load(seq_dir / "validation_sequences.npy")
        
        print(f"✅ Sequences loaded:")
        print(f"   Training: {len(train_seqs):,} (target: 1,790,972)")
        print(f"   Validation: {len(val_seqs):,} (target: 385,804)")
        print(f"   Test: {len(test_seqs):,} (target: 387,986)")
        print(f"   Shape: {train_seqs.shape} (target: (10, 52))")
    except:
        print("❌ Could not load sequence files")
    
    # Check graph data
    graph_dir = Path("./graphs")
    
    try:
        train_graph = np.load(graph_dir / "training_graph_data.pkl", allow_pickle=True)
        val_graph = np.load(graph_dir / "validation_graph_data.pkl", allow_pickle=True)
        test_graph = np.load(graph_dir / "test_graph_data.pkl", allow_pickle=True)
        
        print(f"\n✅ Graphs loaded:")
        print(f"   Training: {train_graph['num_nodes']} nodes, {train_graph['num_edges']} edges")
        print(f"   Validation: {val_graph['num_nodes']} nodes, {val_graph['num_edges']} edges") 
        print(f"   Test: {test_graph['num_nodes']} nodes, {test_graph['num_edges']} edges")
        print(f"   Features: {train_graph['features_dim']} (target: 52)")
    except:
        print("❌ Could not load graph files")
    
    # Check reward system
    print(f"\n🎯 REWARD SYSTEM VERIFICATION:")
    print("   Need to verify reward assignment: Normal=1.0, Known Attack=1.5, Zero-Day=3.0")
    
    # Check zero-day attacks
    print(f"\n🔍 ZERO-DAY ATTACK VERIFICATION:")
    print("   Need to identify which test attacks are zero-day (unseen during training)")

if __name__ == "__main__":
    verify_table3_compliance()