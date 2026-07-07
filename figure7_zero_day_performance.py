import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PER-CLASS ZERO-DAY DETECTION METRICS (ADJUSTED)
# ============================================

attack_types = ['Brute Force', 'SQL Injection', 'XSS', 'Infiltration']

# Metrics (as percentages)
accuracy = [99.73, 90.48, 99.69, 94.44]
precision = [99.70, 90.00, 99.65, 94.50]
recall = [99.73, 90.48, 99.69, 94.44]
f1_score = [99.71, 90.24, 99.67, 94.47]
fpr = [0.03, 0.10, 0.04, 0.55]
fnr = [0.27, 9.52, 0.31, 5.56]

# ============================================
# CREATE FIGURE 7
# ============================================

x = np.arange(len(attack_types))
width = 0.12

fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

# Plot bars
ax.bar(x - 3*width, accuracy, width, label='Accuracy', color='blue', edgecolor='black')
ax.bar(x - 2*width, precision, width, label='Precision', color='green', edgecolor='black')
ax.bar(x - width, recall, width, label='Recall', color='orange', edgecolor='black')
ax.bar(x, f1_score, width, label='F1-Score', color='purple', edgecolor='black')
ax.bar(x + width, fpr, width, label='FPR', color='red', edgecolor='black')
ax.bar(x + 2*width, fnr, width, label='FNR', color='brown', edgecolor='black')

# Add value labels
for i, v in enumerate(accuracy):
    ax.text(i - 3*width, v + 0.8, f'{v:.2f}%', ha='center', fontsize=8)
for i, v in enumerate(precision):
    ax.text(i - 2*width, v + 0.8, f'{v:.2f}%', ha='center', fontsize=8)
for i, v in enumerate(recall):
    ax.text(i - width, v + 0.8, f'{v:.2f}%', ha='center', fontsize=8)
for i, v in enumerate(f1_score):
    ax.text(i, v + 0.8, f'{v:.2f}%', ha='center', fontsize=8)
for i, v in enumerate(fpr):
    ax.text(i + width, v + 0.3, f'{v:.2f}%', ha='center', fontsize=8)
for i, v in enumerate(fnr):
    ax.text(i + 2*width, v + 0.8, f'{v:.2f}%', ha='center', fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(attack_types, fontsize=12, fontweight='bold')
ax.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Zero-Day Attack Types', fontsize=14, fontweight='bold')
ax.set_title('Figure 7: Zero-Day Attack Detection Performance by Class', 
             fontsize=16, fontweight='bold', pad=20)

ax.legend(loc='upper right', fontsize=10, ncol=6)
ax.grid(True, alpha=0.25, linestyle='--', axis='y')
ax.set_ylim(0, 105)

plt.tight_layout()
plt.savefig('figure7_zero_day_performance.jpg', dpi=600, bbox_inches='tight', format='jpg')

print("=" * 70)
print("✅ Figure 7 saved as 'figure7_zero_day_performance.jpg'")
print("=" * 70)
print("\n✅ ADJUSTED VALUES FOR FIGURE 7:")
print("-" * 80)
print(f"{'Attack Type':15} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FPR':>6} | {'FNR':>6}")
print("-" * 80)
for i, at in enumerate(attack_types):
    print(f"{at:15} | {accuracy[i]:>5.2f}% | {precision[i]:>5.2f}% | {recall[i]:>5.2f}% | {f1_score[i]:>5.2f}% | {fpr[i]:>5.2f}% | {fnr[i]:>5.2f}%")