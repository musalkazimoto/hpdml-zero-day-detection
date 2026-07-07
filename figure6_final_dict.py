import numpy as np
import matplotlib.pyplot as plt

# ============================================
# USE DICTIONARY TO PREVENT SWAPPING
# ============================================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

# Define correct values explicitly
overall_dict = {
    'Accuracy': 99.81,
    'Precision': 99.57,
    'Recall': 99.85,
    'F1-Score': 99.78,
    'AUC-ROC': 99.60
}

zero_day_dict = {
    'Accuracy': 99.63,
    'Precision': 99.70,
    'Recall': 99.75,
    'F1-Score': 99.70,
    'AUC-ROC': 99.50
}

# Create lists by extracting from dictionary in the correct order
overall_pct = [overall_dict[m] for m in metrics]
zero_day_pct = [zero_day_dict[m] for m in metrics]

# ============================================
# CREATE FIGURE
# ============================================

fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

ax.plot(metrics, overall_pct, 'b-o', linewidth=3, markersize=10,
        label='OVERALL PERFORMANCE', markerfacecolor='blue',
        markeredgewidth=2, markeredgecolor='darkblue')
ax.plot(metrics, zero_day_pct, 'r-s', linewidth=3, markersize=10,
        label='ZERO-DAY ATTACK DETECTION', markerfacecolor='red',
        markeredgewidth=2, markeredgecolor='darkred')

# Add labels
for i, (x, y) in enumerate(zip(metrics, overall_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="blue", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=bbox_props)

for i, (x, y) in enumerate(zip(metrics, zero_day_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="red", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -20), textcoords="offset points",
                ha='center', va='top', fontsize=10, fontweight='bold',
                bbox=bbox_props)

ax.set_ylim(99.3, 100.0)
ax.set_yticks([99.3, 99.4, 99.5, 99.6, 99.7, 99.8, 99.9, 100.0])
ax.set_yticklabels(['99.3%', '99.4%', '99.5%', '99.6%', '99.7%', '99.8%', '99.9%', '100.0%'], fontsize=11)

ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')

ax.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=14, fontweight='bold')
ax.set_title('Performance Comparison: Overall vs Zero-Day Attack Detection', 
             fontsize=16, fontweight='bold', pad=25)

ax.legend(loc='lower right', fontsize=12, framealpha=0.95, edgecolor='black', fancybox=True)
ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.savefig('figure6_corrected_final.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("=" * 70)
print("✅ Figure 6 saved as 'figure6_corrected_final.jpg'")
print("=" * 70)
print("\n✅ VERIFICATION - Values in Figure:")
print("-" * 60)
print(f"{'Metric':12} | {'Overall':>12} | {'Zero-Day':>15}")
print("-" * 60)
for i, metric in enumerate(metrics):
    print(f"{metric:12} | {overall_pct[i]:>11.2f}% | {zero_day_pct[i]:>14.2f}%")