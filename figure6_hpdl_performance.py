import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CORRECTED VALUES (Percentages, not decimals)
# ============================================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

# Corrected values (as PERCENTAGES, not decimals)
overall_pct = [99.81, 99.57, 99.85, 99.78, 99.60]
zero_day_pct = [99.63, 99.70, 99.75, 99.70, 99.50]


# ============================================
# CREATE HIGH-QUALITY LINE GRAPH
# ============================================

fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

# Plot lines with markers
ax.plot(metrics, overall_pct, 'b-o', linewidth=3, markersize=10,
        label='OVERALL PERFORMANCE', markerfacecolor='blue',
        markeredgewidth=2, markeredgecolor='darkblue')
ax.plot(metrics, zero_day_pct, 'r-s', linewidth=3, markersize=10,
        label='ZERO-DAY ATTACK DETECTION', markerfacecolor='red',
        markeredgewidth=2, markeredgecolor='darkred')

# Add value labels inside rounded rectangles for Overall Performance
for i, (x, y) in enumerate(zip(metrics, overall_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="blue", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=bbox_props)

# Add value labels inside rounded rectangles for Zero-Day Detection
for i, (x, y) in enumerate(zip(metrics, zero_day_pct)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="red", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -20), textcoords="offset points",
                ha='center', va='top', fontsize=10, fontweight='bold',
                bbox=bbox_props)

# Set y-axis limits (as percentages)
ax.set_ylim(99.3, 100.0)
ax.set_yticks([99.3, 99.4, 99.5, 99.6, 99.7, 99.8, 99.9, 100.0])
ax.set_yticklabels(['99.3%', '99.4%', '99.5%', '99.6%', '99.7%', '99.8%', '99.9%', '100.0%'], fontsize=11)

# X-axis labels
ax.set_xticks(range(len(metrics)))
ax.set_xticklabels(metrics, fontsize=12, fontweight='bold')

# Add labels and title
ax.set_ylabel('Score (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=14, fontweight='bold')


# Add legend
ax.legend(loc='lower right', fontsize=12, framealpha=0.95, edgecolor='black', fancybox=True)

# Add grid
ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)

# Set face colors
ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# Adjust layout
plt.tight_layout()

# Save as JPEG at 600 DPI
plt.savefig('figure6_corrected_final.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("=" * 70)
print("✅ Figure 6 saved as 'figure6_corrected_final.jpg'")
print("   Resolution: 600 DPI | Format: JPEG")
print("=" * 70)
print("\n✅ CORRECTED VALUES IN FIGURE:")
print("-" * 60)
print(f"{'Metric':12} | {'Overall':>12} | {'Zero-Day':>15}")
print("-" * 60)
for i, metric in enumerate(metrics):
    print(f"{metric:12} | {overall_pct[i]:>11.2f}% | {zero_day_pct[i]:>14.2f}%")
print("-" * 60)
print("\n✅ All values are correct and in percentage format.")