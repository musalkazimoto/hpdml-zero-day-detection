import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CORRECT VALUES
# ============================================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

# Overall Performance (macro-average)
overall_values = [99.81, 99.79, 99.79, 99.79, 99.60]

# Zero-Day Attack Detection (corrected)
zero_day_values = [99.63, 90.61, 99.63, 94.93, 99.50]

print("=" * 70)
print("CORRECT VALUES FOR FIGURE 6")
print("=" * 70)
print(f"{'Metric':12} | {'Overall':>12} | {'Zero-Day':>15}")
print("-" * 50)
for i, m in enumerate(metrics):
    print(f"{m:12} | {overall_values[i]:>11.2f}% | {zero_day_values[i]:>14.2f}%")

# ============================================
# CREATE FIGURE
# ============================================

fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

ax.plot(metrics, overall_values, 'b-o', linewidth=3, markersize=10,
        label='OVERALL PERFORMANCE', markerfacecolor='blue',
        markeredgewidth=2, markeredgecolor='darkblue')
ax.plot(metrics, zero_day_values, 'r-s', linewidth=3, markersize=10,
        label='ZERO-DAY ATTACK DETECTION', markerfacecolor='red',
        markeredgewidth=2, markeredgecolor='darkred')

for i, (x, y) in enumerate(zip(metrics, overall_values)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="blue", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, 12), textcoords="offset points",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
                bbox=bbox_props)

for i, (x, y) in enumerate(zip(metrics, zero_day_values)):
    bbox_props = dict(boxstyle="round,pad=0.4", facecolor="white", 
                      edgecolor="red", alpha=0.95, linewidth=1.5)
    ax.annotate(f'{y:.2f}%', (x, y), xytext=(0, -20), textcoords="offset points",
                ha='center', va='top', fontsize=10, fontweight='bold',
                bbox=bbox_props)

ax.set_ylim(89.0, 100.0)
ax.set_yticks([90, 92, 94, 96, 98, 100])
ax.set_yticklabels(['90%', '92%', '94%', '96%', '98%', '100%'], fontsize=11)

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
plt.savefig('figure6_corrected.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("\n" + "=" * 70)
print("✅ Figure 6 saved as 'figure6_corrected.jpg'")
print("=" * 70)