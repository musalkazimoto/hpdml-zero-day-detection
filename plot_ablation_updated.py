import matplotlib.pyplot as plt
import numpy as np

# Metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

# Data
models = {
    'HPDL (Zero-Day)': [99.79, 99.70, 99.75, 99.70],
    'LSTM+GNN (no Q-Learning)': [99.2, 99.0, 98.8, 98.9],
    'LSTM Only': [98.5, 98.2, 97.5, 97.8],
    'GNN Only': [85.0, 84.5, 84.2, 84.3]
}

# Colors
colors = ['#1B5E8A', '#E87A5D', '#5BA0D9', '#D95B43']

# Create figure
fig, ax = plt.subplots(figsize=(12, 7))

# Plot lines
for i, (model_name, values) in enumerate(models.items()):
    ax.plot(metrics, values, marker='o', linewidth=2.5, markersize=7,
            color=colors[i], linestyle='-', label=model_name)

# Set y-axis
ax.set_ylim(80, 101)
ax.set_yticks(np.arange(80, 101, 5))
ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=12, fontweight='bold')

# Grid
ax.grid(True, linestyle='--', alpha=0.5)

# Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add summary box (top right)
summary_text = (
    "Performance Improvements (HPDL vs):\n"
    "vs LSTM Only: +1.3% Accuracy, +4.8% Recall\n"
    "vs GNN Only: +17.4% Accuracy, +18.8% Recall\n\n"
    "AUC-ROC (all models): 0.9960"
)

props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=1)
ax.text(0.97, 0.97, summary_text, transform=ax.transAxes, fontsize=9,
        verticalalignment='top', horizontalalignment='right', bbox=props,
        fontfamily='monospace')

plt.tight_layout()
plt.savefig('figure6_with_summary_box.jpeg', dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
plt.savefig('figure6_with_summary_box.png', dpi=300, bbox_inches='tight', facecolor='white')

print("=" * 60)
print("FIGURE 6 - WITH SUMMARY BOX")
print("=" * 60)
print("\n✅ Files saved:")
print("   - figure6_with_summary_box.jpeg")
print("   - figure6_with_summary_box.png")
print("\n📊 Summary box includes:")
print("   vs LSTM Only: +1.3% Accuracy, +4.8% Recall")
print("   vs GNN Only: +17.4% Accuracy, +18.8% Recall")
print("   AUC-ROC: 0.9960")