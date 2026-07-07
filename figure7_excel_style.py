import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PER-CLASS ZERO-DAY DETECTION METRICS
# ============================================

attack_types = ['Brute Force', 'SQL Injection', 'XSS', 'Infiltration']

# Metrics (as percentages)
accuracy = [99.73, 90.48, 99.69, 94.44]
precision = [99.70, 90.00, 99.65, 94.50]
recall = [99.73, 90.48, 99.69, 94.44]
f1_score = [99.71, 90.24, 99.67, 94.47]

# ============================================
# CREATE BAR GRAPH (Excel Style - Figure 2)
# ============================================

x = np.arange(len(attack_types))
width = 0.20

fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

# Bars
bars1 = ax.bar(x - 1.5*width, accuracy, width, label='Accuracy', color='#4472C4', edgecolor='black', linewidth=1)
bars2 = ax.bar(x - 0.5*width, precision, width, label='Precision', color='#ED7D31', edgecolor='black', linewidth=1)
bars3 = ax.bar(x + 0.5*width, recall, width, label='Recall', color='#70AD47', edgecolor='black', linewidth=1)
bars4 = ax.bar(x + 1.5*width, f1_score, width, label='F1-Score', color='#FFC000', edgecolor='black', linewidth=1)

# Add value labels
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.3, f'{height:.2f}%', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')

# Labels and title
ax.set_xticks(x)
ax.set_xticklabels(attack_types, fontsize=11, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
ax.set_xlabel('Zero-Day Attack Types', fontsize=12, fontweight='bold')
ax.set_title('Zero-Day Attack Detection Performance by Class', fontsize=14, fontweight='bold', pad=15)

# Legend
ax.legend(loc='upper right', fontsize=10, framealpha=0.95, edgecolor='black')

# Grid
ax.grid(True, alpha=0.25, linestyle='--', axis='y')

# Y-axis
ax.set_ylim(0, 105)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_yticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])

plt.tight_layout()
plt.savefig('figure7_excel_style.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("=" * 70)
print("✅ Figure 7 saved as 'figure7_excel_style.jpg' (600 DPI)")
print("=" * 70)
print("\n✅ VALUES IN FIGURE 7:")
print("-" * 70)
print(f"{'Attack Type':15} | {'Accuracy':>10} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10}")
print("-" * 70)
for i, at in enumerate(attack_types):
    print(f"{at:15} | {accuracy[i]:>9.2f}% | {precision[i]:>9.2f}% | {recall[i]:>9.2f}% | {f1_score[i]:>9.2f}%")
print("-" * 70)