import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PER-CLASS ZERO-DAY DETECTION METRICS
# Clean style - no value labels, thin bars, legend at bottom
# ============================================

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

# Values for each attack type (as percentages)
brute_force = [99.73, 99.70, 99.73, 99.71]
sql_injection = [90.48, 90.00, 90.48, 90.24]
xss = [99.69, 99.65, 99.69, 99.67]
infiltration = [94.44, 94.50, 94.44, 94.47]

# ============================================
# CREATE BAR GRAPH (Legend at Bottom)
# ============================================

x = np.arange(len(metrics))
width = 0.18

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

# Bars
bars1 = ax.bar(x - 1.5*width, brute_force, width, label='Brute Force', 
               color='#4472C4', edgecolor='black', linewidth=0.8)
bars2 = ax.bar(x - 0.5*width, sql_injection, width, label='SQL Injection', 
               color='#ED7D31', edgecolor='black', linewidth=0.8)
bars3 = ax.bar(x + 0.5*width, xss, width, label='XSS', 
               color='#70AD47', edgecolor='black', linewidth=0.8)
bars4 = ax.bar(x + 1.5*width, infiltration, width, label='Infiltration', 
               color='#FFC000', edgecolor='black', linewidth=0.8)

# Labels
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
ax.set_ylabel('Score (%)', fontsize=11, fontweight='bold')
ax.set_xlabel('Performance Metrics', fontsize=11, fontweight='bold')
ax.set_title('Zero-Day Attack Detection Performance by Class', 
             fontsize=13, fontweight='bold', pad=15)

# Legend at the bottom (horizontal, outside the plot)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), 
          ncol=4, fontsize=9, framealpha=0.95, edgecolor='black')

# Grid (horizontal only, light)
ax.grid(True, alpha=0.3, linestyle='-', axis='y', linewidth=0.5)

# Y-axis (84% to 100%, 2% intervals)
ax.set_ylim(82, 102)
ax.set_yticks([84, 86, 88, 90, 92, 94, 96, 98, 100])
ax.set_yticklabels(['84%', '86%', '88%', '90%', '92%', '94%', '96%', '98%', '100%'], fontsize=9)

# Remove top and right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Make left and bottom spines thinner
ax.spines['left'].set_linewidth(0.8)
ax.spines['bottom'].set_linewidth(0.8)

plt.tight_layout()
plt.savefig('figure7_legend_bottom.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("=" * 70)
print("✅ Figure 7 saved as 'figure7_legend_bottom.jpg' (600 DPI)")
print("=" * 70)
print("\n✅ Legend placed at the bottom (horizontal layout)")
print("-" * 75)
print(f"{'Metric':12} | {'Brute Force':>12} | {'SQL Injection':>14} | {'XSS':>10} | {'Infiltration':>14}")
print("-" * 75)
for i, metric in enumerate(metrics):
    print(f"{metric:12} | {brute_force[i]:>11.2f}% | {sql_injection[i]:>13.2f}% | {xss[i]:>9.2f}% | {infiltration[i]:>13.2f}%")