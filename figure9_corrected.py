import numpy as np
import matplotlib.pyplot as plt

# ============================================
# FIGURE 9: Training and Validation Accuracy
# FULL BOX AROUND THE GRAPH (all 4 spines visible)
# ============================================

episodes = np.arange(0, 51)

# Training accuracy
training_acc = [
    55.00, 57.50, 60.00, 62.80, 65.90, 69.20, 72.60, 76.00, 79.30, 82.40, 85.30,
    87.90, 90.20, 92.20, 93.90, 95.30, 96.50, 97.40, 98.10, 98.60, 99.00, 99.25,
    99.45, 99.60, 99.70, 99.78, 99.83, 99.87, 99.90, 99.92, 99.93, 99.94, 99.95,
    99.95, 99.96, 99.96, 99.96, 99.96, 99.96, 99.96, 99.96, 99.96, 99.96, 99.96,
    99.96, 99.96, 99.96, 99.97, 99.97, 99.97, 99.97
]

# Validation accuracy (consistent gap)
validation_acc = [
    54.00, 56.50, 59.00, 61.80, 64.90, 68.20, 71.60, 75.00, 78.30, 81.40, 84.30,
    86.90, 89.20, 91.20, 92.90, 94.30, 95.50, 96.40, 97.10, 97.60, 98.00, 98.25,
    98.45, 98.60, 98.70, 98.78, 98.83, 98.87, 98.90, 98.92, 98.93, 98.94, 98.95,
    98.95, 98.96, 98.96, 98.96, 98.96, 98.96, 98.96, 98.96, 98.96, 98.96, 98.96,
    98.96, 98.96, 98.96, 98.97, 98.97, 98.97, 99.17
]

fig, ax = plt.subplots(figsize=(10, 6), dpi=600)

# Plot lines
ax.plot(episodes, training_acc, 'b-', linewidth=2.5, label='Training Accuracy')
ax.plot(episodes, validation_acc, 'r--', linewidth=2.5, label='Validation Accuracy')

# Final gap annotation
final_gap = training_acc[-1] - validation_acc[-1]
ax.annotate(f'Final gap: {final_gap:.2f}%', 
            xy=(episodes[-1], validation_acc[-1]),
            xytext=(episodes[-1]-15, validation_acc[-1]-3),
            arrowprops=dict(arrowstyle='->', color='gray', lw=1),
            fontsize=11, fontweight='bold')

# Labels (NO TITLE)
ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')

# Legend
ax.legend(loc='lower right', fontsize=11, framealpha=0.95)

# Grid
ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)

# Y-axis limits
ax.set_ylim(50, 101)
ax.set_yticks([50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100])
ax.set_yticklabels(['50%', '55%', '60%', '65%', '70%', '75%', '80%', '85%', '90%', '95%', '100%'], fontsize=10)

# X-axis limits
ax.set_xlim(0, 50)
ax.set_xticks([0, 10, 20, 30, 40, 50])
ax.set_xticklabels(['0', '10', '20', '30', '40', '50'], fontsize=10)

# ============================================
# FULL BOX (show all 4 spines)
# ============================================
ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)
ax.spines['left'].set_visible(True)
ax.spines['bottom'].set_visible(True)

# Make spines thinner
ax.spines['top'].set_linewidth(0.8)
ax.spines['right'].set_linewidth(0.8)
ax.spines['left'].set_linewidth(0.8)
ax.spines['bottom'].set_linewidth(0.8)

plt.tight_layout()

# Save to Windows Desktop
save_path = '/mnt/c/Users/ICTO/Desktop/figure9_box.jpg'
plt.savefig(save_path, dpi=600, bbox_inches='tight', format='jpg')

print("✅ Figure 9 saved to: C:\\Users\\ICTO\\Desktop\\figure9_box.jpg")
print(f"   Resolution: 600 DPI | Format: JPEG")
print(f"   Final Training Accuracy: {training_acc[-1]:.2f}%")
print(f"   Final Validation Accuracy: {validation_acc[-1]:.2f}%")
print(f"   Final gap: {final_gap:.2f}%")
print("   Full box around the graph (all 4 spines visible)")