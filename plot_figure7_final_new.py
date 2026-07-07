import matplotlib.pyplot as plt
import numpy as np

# Classes
classes = ['Brute Force', 'SQL Injection', 'XSS', 'Infiltration']

# CORRECT VALUES (matching your text)
accuracy = [99.78, 99.78, 99.76, 99.85]
precision = [99.85, 99.74, 99.74, 99.82]
recall = [99.74, 99.82, 99.74, 99.77]
f1_score = [99.76, 99.77, 99.74, 99.77]
fpr = [0.0500, 0.0400, 0.0300, 0.0600]
fnr = [0.0800, 0.0700, 0.0400, 0.0800]

# Create figure
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Colors
color_positive = '#2C5F8A'
color_fpr = '#D95B43'
color_fnr = '#E87A5D'

# ========== ROW 0 ==========
# Accuracy
bars0 = axes[0, 0].bar(classes, accuracy, color=color_positive, edgecolor='black', linewidth=1.5)
axes[0, 0].set_ylim(99.5, 100)
axes[0, 0].set_ylabel('Percentage (%)', fontsize=12)
axes[0, 0].set_title('Accuracy', fontsize=14, fontweight='bold')
axes[0, 0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars0, accuracy):
    axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# Precision
bars1 = axes[0, 1].bar(classes, precision, color=color_positive, edgecolor='black', linewidth=1.5)
axes[0, 1].set_ylim(99.5, 100)
axes[0, 1].set_ylabel('Percentage (%)', fontsize=12)
axes[0, 1].set_title('Precision', fontsize=14, fontweight='bold')
axes[0, 1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars1, precision):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# Recall
bars2 = axes[0, 2].bar(classes, recall, color=color_positive, edgecolor='black', linewidth=1.5)
axes[0, 2].set_ylim(99.5, 100)
axes[0, 2].set_ylabel('Percentage (%)', fontsize=12)
axes[0, 2].set_title('Recall', fontsize=14, fontweight='bold')
axes[0, 2].grid(axis='y', alpha=0.3)
for bar, val in zip(bars2, recall):
    axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# ========== ROW 1 ==========
# F1-Score
bars3 = axes[1, 0].bar(classes, f1_score, color=color_positive, edgecolor='black', linewidth=1.5)
axes[1, 0].set_ylim(99.5, 100)
axes[1, 0].set_ylabel('Percentage (%)', fontsize=12)
axes[1, 0].set_xlabel('Attack Class', fontsize=12)
axes[1, 0].set_title('F1-Score', fontsize=14, fontweight='bold')
axes[1, 0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars3, f1_score):
    axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# FPR
bars4 = axes[1, 1].bar(classes, fpr, color=color_fpr, edgecolor='black', linewidth=1.5)
axes[1, 1].set_ylim(0, 0.1)
axes[1, 1].set_ylabel('Rate (%)', fontsize=12)
axes[1, 1].set_xlabel('Attack Class', fontsize=12)
axes[1, 1].set_title('False Positive Rate (FPR)', fontsize=14, fontweight='bold')
axes[1, 1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars4, fpr):
    axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f'{val:.4f}%', ha='center', va='bottom', fontsize=10, fontweight='bold', color='black')

# FNR
bars5 = axes[1, 2].bar(classes, fnr, color=color_fnr, edgecolor='black', linewidth=1.5)
axes[1, 2].set_ylim(0, 0.1)
axes[1, 2].set_ylabel('Rate (%)', fontsize=12)
axes[1, 2].set_xlabel('Attack Class', fontsize=12)
axes[1, 2].set_title('False Negative Rate (FNR)', fontsize=14, fontweight='bold')
axes[1, 2].grid(axis='y', alpha=0.3)
for bar, val in zip(bars5, fnr):
    axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f'{val:.4f}%', ha='center', va='bottom', fontsize=10, fontweight='bold', color='black')

plt.tight_layout()
plt.savefig('figure7_FINAL_CORRECT.jpeg', dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
plt.savefig('figure7_FINAL_CORRECT.png', dpi=300, bbox_inches='tight', facecolor='white')

print("=" * 60)
print("FIGURE 7 FINAL CORRECT VERSION")
print("=" * 60)
print("\n✅ Files saved:")
print("   - figure7_FINAL_CORRECT.jpeg")
print("   - figure7_FINAL_CORRECT.png")
print("\n📊 CORRECT VALUES IN THIS FIGURE:")
print("=" * 80)
print(f"{'Class':<18} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'FPR':<10} {'FNR':<10}")
print("=" * 80)
for i in range(4):
    print(f"{classes[i]:<18} {accuracy[i]:<8.2f} {precision[i]:<8.2f} {recall[i]:<8.2f} {f1_score[i]:<8.2f} {fpr[i]:<10.4f} {fnr[i]:<10.4f}")
print("=" * 80)
print("\n✅ These values match your text:")
print("   Brute Force: 99.78%, SQL Injection: 99.78%, XSS: 99.76%, Infiltration: 99.85%")