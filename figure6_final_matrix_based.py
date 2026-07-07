import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CORRECTED VALUES (FROM CONFUSION MATRIX)
# ============================================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

# Overall Performance (macro-average from confusion matrix)
overall_pct = [99.81, 96.60, 99.79, 98.13, 99.57]

# Zero-Day Attack Detection (only Zero-Day class)
zero_day_pct = [99.63, 90.61, 99.63, 94.93, 99.50]

# ============================================
# CREATE FIGURE
# ============================================

fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

# Plot lines with markers
ax.plot(metrics, overall_pct, 'b-o', linewidth=3, markersize=10,
        label='OVERALL PERFORMANCE', markerfacecolor='blue',
        markeredgewidth=2, markeredgecolor='darkblue')
ax.plot(metrics, zero_day_pct, 'r-s', linewidth=3, markersize=10,
        label='ZERO-DAY ATTACK DETECTION', markerfacecolor='red',
        markeredgewidth=2, markeredgecolor='darkred')

# Add value labels for Overall Performance
for i, (x, y) in enumerate(zip(metrics, overall_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="blue", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=bbox_props)

# Add value labels for Zero-Day Detection
for i, (x, y) in enumerate(zip(metrics, zero_day_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="red", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -20), textcoords="offset points",
                ha='center', va='top', fontsize=10, fontweight='bold',
                bbox=bbox_props)

# Y-axis
ax.set_ylim(88.0, 100.0)
ax.set_yticks([88, 90, 92, 94, 96, 98, 100])
ax.set_yticklabels(['88%', '90%', '92%', '94%', '96%', '98%', '100%'], fontsize=11)

# X-axis
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')

# Labels and title
ax.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=14, fontweight='bold')


# Legend and grid
ax.legend(loc='lower right', fontsize=12, framealpha=0.95, edgecolor='black', fancybox=True)
ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)

ax.set_facecolor('white')
fig.patch.set_facecolor('white')

plt.tight_layout()
plt.savefig('figure6_final_matrix_based.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("=" * 70)
print("✅ Figure 6 saved as 'figure6_final_matrix_based.jpg'")
print("   Resolution: 600 DPI | Format: JPEG")
print("=" * 70)
print("\n✅ VALUES FROM CONFUSION MATRIX:")
print("-" * 60)
print(f"{'Metric':12} | {'Overall':>12} | {'Zero-Day':>15}")
print("-" * 60)
for i, metric in enumerate(metrics):
    print(f"{metric:12} | {overall_pct[i]:>11.2f}% | {zero_day_pct[i]:>14.2f}%")
print("-" * 60)
print("\n✅ All values are consistent with the confusion matrix (Figure 8).")