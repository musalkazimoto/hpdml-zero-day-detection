import matplotlib.pyplot as plt
import numpy as np
import os

# ============================================
# YOUR CUSTOM PATH - SAVE TO THIS FOLDER
# ============================================
save_path = r"G:\HPDML\zero-day-research\zeroday_Factors"

# Create the directory if it doesn't exist
os.makedirs(save_path, exist_ok=True)
print(f"Saving to: {save_path}")

# ============================================
# DATA (CORRECTED VALUES)
# ============================================
framework_types = ['ML/AI-Based', 'Hybrid', 'Anomaly-Based', 'Signature-Based']
accuracy = [96.95, 93.82, 86.00, 41.20]
fpr = [1.50, 1.88, 5.80, 0.50]
counts = [21, 6, 2, 1]

# ============================================
# PUBLICATION STYLE SETUP
# ============================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Professional colors
accuracy_color = '#2C3E50'  # Dark blue-gray
fpr_color = '#E74C3C'       # Professional red
avg_line_color = '#7F8C8D'  # Gray

# ============================================
# CREATE FIGURE WITH TWO SUBPLOTS - FULL CANVAS
# ============================================
# Use figsize that fills A4 proportions (width 8.27 inches, height 11.69 inches)
# But for two subplots side by side, wider is better
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)

# Remove white space around the figure
fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.10, wspace=0.25)

x_pos = np.arange(len(framework_types))
bar_width = 0.65

# ===== SUBPLOT 1: DETECTION ACCURACY =====
bars1 = ax1.bar(x_pos, accuracy, color=accuracy_color, 
                edgecolor='black', linewidth=0.8, width=bar_width)

# Add value labels
for bar, value in zip(bars1, accuracy):
    if value > 50:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 3, 
                 f'{value:.2f}%', ha='center', va='top', 
                 fontweight='bold', fontsize=11, color='white')
    else:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, 
                 f'{value:.2f}%', ha='center', va='bottom', 
                 fontweight='bold', fontsize=11, color='black')

# Add count annotations
for bar, count in zip(bars1, counts):
    ax1.annotate(f'n={count}', xy=(bar.get_x() + bar.get_width()/2, -2), 
                 ha='center', va='top', fontsize=9, color='gray')

# Axes labels and title
ax1.set_xlabel('Framework Type', fontsize=12, fontweight='bold')
ax1.set_ylabel('Detection Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('(a) Detection Accuracy', fontsize=13, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(framework_types, fontsize=10)
ax1.set_ylim(0, 105)
ax1.set_yticks(np.arange(0, 110, 20))

# Add overall average line
overall_avg_accuracy = 91.74
ax1.axhline(y=overall_avg_accuracy, color=avg_line_color, 
            linestyle='--', linewidth=1.5, alpha=0.8)
ax1.text(len(framework_types) - 0.5, overall_avg_accuracy + 2, 
         f'Overall Avg: {overall_avg_accuracy:.2f}%', 
         ha='right', va='bottom', fontsize=8, color=avg_line_color, style='italic')

ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.set_axisbelow(True)

# ===== SUBPLOT 2: FALSE POSITIVE RATE =====
bars2 = ax2.bar(x_pos, fpr, color=fpr_color, 
                edgecolor='black', linewidth=0.8, width=bar_width)

# Add value labels
for bar, value in zip(bars2, fpr):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15, 
             f'{value:.2f}%', ha='center', va='bottom', 
             fontweight='bold', fontsize=11, color='black')

# Add count annotations
for bar, count in zip(bars2, counts):
    ax2.annotate(f'n={count}', xy=(bar.get_x() + bar.get_width()/2, -0.25), 
                 ha='center', va='top', fontsize=9, color='gray')

# Axes labels and title
ax2.set_xlabel('Framework Type', fontsize=12, fontweight='bold')
ax2.set_ylabel('False Positive Rate (%)', fontsize=12, fontweight='bold')
ax2.set_title('(b) False Positive Rate', fontsize=13, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(framework_types, fontsize=10)
ax2.set_ylim(0, 7.5)
ax2.set_yticks(np.arange(0, 8, 1))

# Add overall average FPR line
overall_avg_fpr = 1.87
ax2.axhline(y=overall_avg_fpr, color=avg_line_color, 
            linestyle='--', linewidth=1.5, alpha=0.8)
ax2.text(len(framework_types) - 0.5, overall_avg_fpr + 0.3, 
         f'Overall Avg: {overall_avg_fpr:.2f}%', 
         ha='right', va='bottom', fontsize=8, color=avg_line_color, style='italic')

ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.set_axisbelow(True)

# ===== NO MAIN TITLE - REMOVED =====
# (previously fig.suptitle was here)

# ===== TIGHT LAYOUT TO FILL CANVAS =====
plt.tight_layout()

# ============================================
# SAVE ONLY JPEG FILE AT 300 DPI
# ============================================

jpeg_path = os.path.join(save_path, 'figure_1_framework_performance.jpg')
plt.savefig(jpeg_path, dpi=300, bbox_inches='tight', facecolor='white', 
            format='jpg', pad_inches=0.05)
print(f"✓ JPEG saved to: {jpeg_path}")

plt.close(fig)

# ============================================
# VERIFY FILE
# ============================================
if os.path.exists(jpeg_path):
    file_size = os.path.getsize(jpeg_path) / 1024
    print(f"\n✅ File verified!")
    print(f"   Path: {jpeg_path}")
    print(f"   Size: {file_size:.2f} KB")
    print(f"   Resolution: 300 DPI")
    print(f"   Format: Full canvas, no title")
else:
    print(f"\n❌ Error: File was not saved!")

print("\n" + "="*60)
print("FIGURE GENERATION COMPLETE")
print("="*60)
print(f"Saved to: {save_path}")
print("  🖼️ figure_1_framework_performance.jpg")
print("="*60)
print("\n✅ Figure features:")
print("   - Full canvas (no empty space)")
print("   - No main title")
print("   - High resolution (300 DPI)")
print("="*60)