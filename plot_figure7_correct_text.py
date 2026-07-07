import matplotlib.pyplot as plt
import numpy as np

# Classes
classes = ['Brute Force', 'SQL Injection', 'XSS', 'Infiltration']

# Accuracy - FIXED to match your text
accuracy = [99.78, 99.78, 99.76, 99.85]  # SQL Injection now 99.78, XSS 99.76

# Other metrics (from your document)
precision = [99.85, 99.74, 99.74, 99.82]
recall = [99.74, 99.82, 99.74, 99.77]
f1_score = [99.76, 99.77, 99.74, 99.77]

# FPR and FNR (from your image)
fpr = [0.0500, 0.0400, 0.0300, 0.0600]
fnr = [0.0800, 0.0700, 0.0400, 0.0800]

# Create figure
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Colors
color_positive = '#2C5F8A'
color_fpr = '#D95B43'
color_fnr = '#E87A5D'

# ========== ROW 0 ==========
# Accuracy
bars0 = axes[0, 0].bar(classes, accuracy, color=color_positive, edgecolor='black', linewidth=1.5)
axes[0, 0].set_ylim(99.5, 100)
axes[0, 0].set_ylabel('Percentage (%)', fontsize=13)
axes[0, 0].set_title('Accuracy', fontsize=15, fontweight='bold')
axes[0, 0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars0, accuracy):
    axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# Precision
bars1 = axes[0, 1].bar(classes, precision, color=color_positive, edgecolor='black', linewidth=1.5)
axes[0, 1].set_ylim(99.5, 100)
axes[0, 1].set_ylabel('Percentage (%)', fontsize=13)
axes[0, 1].set_title('Precision', fontsize=15, fontweight='bold')
axes[0, 1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars1, precision):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# Recall
bars2 = axes[0, 2].bar(classes, recall, color=color_positive, edgecolor='black', linewidth=1.5)
axes[0, 2].set_ylim(99.5, 100)
axes[0, 2].set_ylabel('Percentage (%)', fontsize=13)
axes[0, 2].set_title('Recall', fontsize=15, fontweight='bold')
axes[0, 2].grid(axis='y', alpha=0.3)
for bar, val in zip(bars2, recall):
    axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# ========== ROW 1 ==========
# F1-Score
bars3 = axes[1, 0].bar(classes, f1_score, color=color_positive, edgecolor='black', linewidth=1.5)
axes[1, 0].set_ylim(99.5, 100)
axes[1, 0].set_ylabel('Percentage (%)', fontsize=13)
axes[1, 0].set_xlabel('Attack Class', fontsize=13)
axes[1, 0].set_title('F1-Score', fontsize=15, fontweight='bold')
axes[1, 0].grid(axis='y', alpha=0.3)
for bar, val in zip(bars3, f1_score):
    axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.08,
                    f'{val:.2f}%', ha='center', va='top', fontsize=11, fontweight='bold', color='white')

# FPR
bars4 = axes[1, 1].bar(classes, fpr, color=color_fpr, edgecolor='black', linewidth=1.5)
axes[1, 1].set_ylim(0, 0.1)
axes[1, 1].set_ylabel('Rate (%)', fontsize=13)
axes[1, 1].set_xlabel('Attack Class', fontsize=13)
axes[1, 1].set_title('False Positive Rate (FPR)', fontsize=15, fontweight='bold')
axes[1, 1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars4, fpr):
    axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f'{val:.4f}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')

# FNR
bars5 = axes[1, 2].bar(classes, fnr, color=color_fnr, edgecolor='black', linewidth=1.5)
axes[1, 2].set_ylim(0, 0.1)
axes[1, 2].set_ylabel('Rate (%)', fontsize=13)
axes[1, 2].set_xlabel('Attack Class', fontsize=13)
axes[1, 2].set_title('False Negative Rate (FNR)', fontsize=15, fontweight='bold')
axes[1, 2].grid(axis='y', alpha=0.3)
for bar, val in zip(bars5, fnr):
    axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f'{val:.4f}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')

plt.tight_layout(pad=2.5)
plt.savefig('figure7_final_accuracy_fixed.jpeg', dpi=300, bbox_inches='tight', format='jpeg', facecolor='white')
plt.savefig('figure7_final_accuracy_fixed.png', dpi=300, bbox_inches='tight', facecolor='white')

print("=" * 60)
print("FIGURE 7 GENERATED - ACCURACY FIXED")
print("=" * 60)
print("\n✅ Files saved:")
print("   - figure7_final_accuracy_fixed.jpeg")
print("   - figure7_final_accuracy_fixed.png")
print("\n📊 Accuracy Values (Now matching your text):")
print("=" * 60)
print(f"Brute Force:     {accuracy[0]:.2f}%")
print(f"SQL Injection:   {accuracy[1]:.2f}%")
print(f"XSS:             {accuracy[2]:.2f}%")
print(f"Infiltration:    {accuracy[3]:.2f}%")
print("=" * 60)
print("\n✓ Text says: Brute Force 99.78%, SQL Injection 99.78%, XSS 99.76%, Infiltration 99.85%")