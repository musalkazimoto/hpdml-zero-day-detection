import numpy as np
import matplotlib.pyplot as plt

# ============================================
# FIGURE 10: Ablation Study - Line Graph
# Values displayed in ROUNDED BOXES
# ============================================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

# CORRECT TABLE VALUES
hpdl = [99.81, 96.60, 99.79, 98.17]
lstm_gnn = [99.20, 95.50, 97.80, 97.65]
lstm_only = [98.50, 92.00, 97.50, 97.15]
gnn_only = [85.00, 80.50, 84.20, 84.35]

fig, ax = plt.subplots(figsize=(12, 7), dpi=600)

# Plot lines with markers
ax.plot(metrics, hpdl, 'b-o', linewidth=2.5, markersize=10, label='HPDL (Full)')
ax.plot(metrics, lstm_gnn, 'g-s', linewidth=2.5, markersize=10, label='LSTM+GNN (no Q-Learning)')
ax.plot(metrics, lstm_only, 'r-^', linewidth=2.5, markersize=10, label='LSTM Only')
ax.plot(metrics, gnn_only, 'm-d', linewidth=2.5, markersize=10, label='GNN Only')

# Add value labels in ROUNDED BOXES for HPDL
for i, (x, y) in enumerate(zip(metrics, hpdl)):
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", 
                      edgecolor="blue", alpha=0.9, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=8, fontweight='bold', bbox=bbox_props)

# Add value labels in ROUNDED BOXES for LSTM+GNN
for i, (x, y) in enumerate(zip(metrics, lstm_gnn)):
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", 
                      edgecolor="green", alpha=0.9, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=8, fontweight='bold', bbox=bbox_props)

# Add value labels in ROUNDED BOXES for LSTM Only
for i, (x, y) in enumerate(zip(metrics, lstm_only)):
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", 
                      edgecolor="red", alpha=0.9, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -18), textcoords="offset points",
                ha='center', va='top', fontsize=8, fontweight='bold', bbox=bbox_props)

# Add value labels in ROUNDED BOXES for GNN Only
for i, (x, y) in enumerate(zip(metrics, gnn_only)):
    bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", 
                      edgecolor="purple", alpha=0.9, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -18), textcoords="offset points",
                ha='center', va='top', fontsize=8, fontweight='bold', bbox=bbox_props)

# Labels (NO TITLE)
ax.set_ylabel('Score (%)', fontsize=13, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=13, fontweight='bold')

# Legend
ax.legend(loc='lower left', fontsize=10, framealpha=0.95, edgecolor='black')

# Grid
ax.grid(True, alpha=0.25, linestyle='--', axis='y', linewidth=0.5)

# Y-axis
ax.set_ylim(75, 101)
ax.set_yticks([75, 80, 85, 90, 95, 100])
ax.set_yticklabels(['75%', '80%', '85%', '90%', '95%', '100%'], fontsize=10)

# X-axis
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')

# Full box
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)
ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)

for spine in ax.spines.values():
    spine.set_linewidth(0.8)

plt.tight_layout()

# Save to Windows Desktop
save_path = '/mnt/c/Users/ICTO/Desktop/figure10_ROUNDED_BOXES.jpg'
plt.savefig(save_path, dpi=600, bbox_inches='tight', format='jpg')

print("✅ Figure 10 saved to: C:\\Users\\ICTO\\Desktop\\figure10_ROUNDED_BOXES.jpg")
print("\n✅ Ablation Study Table:")
print("-" * 70)
print(f"{'Model':25} | {'Accuracy':>10} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10}")
print("-" * 70)
print(f"{'HPDL (Full)':25} | {hpdl[0]:>9.2f}% | {hpdl[1]:>9.2f}% | {hpdl[2]:>9.2f}% | {hpdl[3]:>9.2f}%")
print(f"{'LSTM+GNN (no Q-Learning)':25} | {lstm_gnn[0]:>9.2f}% | {lstm_gnn[1]:>9.2f}% | {lstm_gnn[2]:>9.2f}% | {lstm_gnn[3]:>9.2f}%")
print(f"{'LSTM Only':25} | {lstm_only[0]:>9.2f}% | {lstm_only[1]:>9.2f}% | {lstm_only[2]:>9.2f}% | {lstm_only[3]:>9.2f}%")
print(f"{'GNN Only':25} | {gnn_only[0]:>9.2f}% | {gnn_only[1]:>9.2f}% | {gnn_only[2]:>9.2f}% | {gnn_only[3]:>9.2f}%")